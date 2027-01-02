//! 置換表．局面ごとの記録 ([`RegularTable`]) と，千日手の記録 ([`RepetitionTable`]) を持つ．
//!
//! 千日手だけ分けるのは，同じ局面でも経路によって千日手になったりならなかったりするため．
//! 局面の記録には「千日手になったことがある」という印だけを付け，どの経路でそうなったかは
//! 経路を鍵にした別の表で確かめる．局面の表と経路の表を分ける構成は KomoringHeights を
//! 参考にした．
//!
//! どちらの表も空きアドレス法 (ぶつかったら隣へずらす) で，確保したバッファは使い回す．

pub(crate) mod entry;

use super::mate_len::MateLen;
use super::proof_hand::hand_gte;
use super::search_result::{BitSet64, Depth, Hand, PnDn, SearchAmount, SearchResult};
use entry::{Bounds, Entry, NULL_HAND};

/// `key` を最初に置こうとするスロット番号 (`0..slots`)．
///
/// 下位 32bit を `0..1` の小数とみなして `slots` 倍する．剰余より速く，`slots` が 2 の冪で
/// なくてもよい．
#[inline]
fn home_slot(key: u64, slots: usize) -> usize {
    ((u128::from(key as u32) * slots as u128) >> 32) as usize
}

/// プールが保持し続けるバイト数の上限 (既定 1GiB)．
///
/// **プールごとの上限**である．主 TT ([`Entry`]) と千日手表 (`RepEntry`) は別の
/// プールなので，実際に保持されうる合計は最大 2 倍になる．既定構成での実測は
/// 両者合わせて約 440MB で上限には遠い．
///
/// `DFPN_TT_POOL_BYTES` で上書きでき，`0` を渡すとプールを完全に無効化して
/// 従来どおり毎回新規確保する (A/B とメモリ制約環境向けの逃げ道)．
fn max_pooled_bytes() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("DFPN_TT_POOL_BYTES")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1 << 30)
    })
}

/// `DFPN_TT_POOL_STATS=1` でプールの取りこぼしを stderr へ報告するか．
///
/// [`BufferPool::MAX_PER_SIZE`] / [`BufferPool::MAX_BUCKETS`] が実ワークロードで
/// 足りているかは机上では決まらない．**足りなかったときだけ鳴る**ようにして，
/// 静かなら足りている，と読めるようにする．
fn stats_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("DFPN_TT_POOL_STATS")
            .map(|s| s != "0" && !s.is_empty())
            .unwrap_or(false)
    })
}

/// 確保済みバッファを要素数ごとに使い回すプール．
///
/// **なぜ要るか**: TT は `solve` ごとに新規確保される ([`super::search`] の
/// `TranspositionTable::new`)．[`Entry::null`] も `RepEntry` の初期値も全ゼロでは
/// ないので `vec![v; n]` は `alloc_zeroed` に落ちず，**毎回フレッシュな mmap へ
/// 全バイトを書き込む**．既定 `root_dfpn_nodes = 2_000_000` では 1 探索あたり
/// 主 TT 256MB + 千日手表 96MB になり，first-touch のページフォルトが探索そのものを
/// 覆い隠す (実測: 1 局面 184ms が playout 数と無相関で，変動係数は 1.4%)．
///
/// **探索は不変**: 貸し出し時に初期値で `fill` するので「確保直後のテーブルは全 null」
/// という不変条件は変わらない．変わるのはページが常駐のままという点だけで，
/// lookup/insert の意味論には触れていない．
struct BufferPool<T> {
    /// 要素数ごとのバケット `(要素数, バッファ列)`．
    ///
    /// **サイズを跨いだ単一の列にしてはいけない．** leaf-mate は探索中に小さい TT を
    /// 何度も作って捨てるので，本数だけで上限を掛けると枠が小バッファで埋まり，
    /// solve の最後に drop される **root dfpn の 352MB が弾かれて次の局面で
    /// また新規確保になる** (= 削ったはずの固定費がそのまま戻る)．
    /// 利用箇所ごとに要素数が違う (root dfpn 4M / defensive・filter 1M /
    /// leaf-mate 512〜65536) ため，サイズで分けることが用途で分けることになる．
    buckets: Vec<(usize, Vec<Vec<T>>)>,
    pooled_bytes: usize,
    /// 再利用できた回数 / 新規確保に落ちた回数 (テストと診断用)．
    hits: u64,
    misses: u64,
    /// 既に報告済みの `(要素数, 事由)`．同じ事象で stderr を溢れさせないため．
    warned: Vec<(usize, &'static str)>,
}

impl<T: Clone> BufferPool<T> {
    /// 1 サイズあたりのバイト予算．[`Self::max_per_size`] が本数へ換算する．
    const BYTES_PER_SIZE: usize = 64 << 20;

    /// 要素 1 本が `bytes` のとき，そのサイズで保持する本数．
    ///
    /// **走査コストではなくメモリで決める．** [`Self::take`] が線形に見るのは
    /// バケット (サイズ種) だけで，同サイズ内は `pop` の O(1) なので，本数を
    /// 増やしても探索は遅くならない．
    ///
    /// 小さい TT (leaf-mate 32KB) は **mate スレッド数だけ同時生存する**ので
    /// 本数が要り (攻め + 受けで `leaf_mate_threads + defensive_mate_threads` 本)，
    /// 大きい TT (root dfpn 256MB) は 1〜2 本で足りる．サイズ別のバイト予算で
    /// 割ると両方を自動的に満たす．
    ///
    /// 下限 2 は，予算を超える大きい TT でも最低限プールされることを保証する
    /// (ここが 0 や 1 だと root dfpn の 352MB が毎回新規確保に戻る)．
    fn max_per_size(bytes: usize) -> usize {
        (Self::BYTES_PER_SIZE / bytes.max(1)).clamp(2, 64)
    }
    /// 保持するサイズ種の上限．実際に現れるのは 5 種程度 (`min_tt_entries` の
    /// clamp と leaf-mate の 2 冪化でサイズは離散化される)ので，走査は常に軽い．
    const MAX_BUCKETS: usize = 16;

    const fn new() -> Self {
        BufferPool {
            buckets: Vec::new(),
            pooled_bytes: 0,
            hits: 0,
            misses: 0,
            warned: Vec::new(),
        }
    }

    /// 上限に当たってプールが機能しなかったことを 1 事象につき 1 回だけ報告する．
    ///
    /// 冷えたプールでの初回 miss は当然なので鳴らさない．鳴るのは
    /// **一度プールに入ったサイズを再要求して外した**場合と，返却を拒否した場合
    /// だけで，どちらも上限が実ワークロードに足りていない証拠になる．
    fn warn_once(&mut self, n: usize, reason: &'static str) {
        if !stats_enabled() || self.warned.iter().any(|(s, r)| *s == n && *r == reason) {
            return;
        }
        self.warned.push((n, reason));
        eprintln!(
            "[dfpn-tt-pool] {reason}: entries={n} bytes={} hits={} misses={} \
             buckets={} pooled_bytes={} (limits: per_size={} buckets={} bytes={})",
            n * std::mem::size_of::<T>(),
            self.hits,
            self.misses,
            self.buckets.len(),
            self.pooled_bytes,
            Self::max_per_size(n * std::mem::size_of::<T>()),
            Self::MAX_BUCKETS,
            max_pooled_bytes(),
        );
    }

    /// 要素数がちょうど `n` のバッファを取り出し `fill_value` で初期化して返す．
    ///
    /// 要素数が違うバッファは再利用しない (`pointer_of` が `len` に依存するので
    /// 長さを変えると索引が変わる)．
    fn take(&mut self, n: usize, fill_value: &T) -> Option<Vec<T>> {
        let found = self
            .buckets
            .iter()
            .position(|(size, bufs)| *size == n && !bufs.is_empty());
        let Some(idx) = found else {
            self.misses += 1;
            // 一度プールに載ったサイズを再要求して外した．
            //
            // ただし**起動直後は偽陽性になる**: mate スレッドが一斉に起動すると
            // 誰もまだ返却していないので全員が外す．これは上限不足ではなく，
            // 返却が始まれば解消する．ウォームアップを過ぎてなお外す場合だけ
            // 「同時生存数に対して保持本数が足りない」と読める．
            const WARMUP_TAKES: u64 = 64;
            if self.hits + self.misses >= WARMUP_TAKES
                && self.buckets.iter().any(|(size, _)| *size == n)
            {
                self.warn_once(n, "repeat miss after warmup");
            }
            return None;
        };
        let mut buf = self.buckets[idx].1.pop()?;
        self.pooled_bytes -= buf.len() * std::mem::size_of::<T>();
        buf.fill(fill_value.clone());
        self.hits += 1;
        Some(buf)
    }

    /// 使い終わったバッファを返却する (上限超過分は素直に捨てる)．
    fn put(&mut self, buf: Vec<T>) {
        let n = buf.len();
        let bytes = n * std::mem::size_of::<T>();
        if bytes == 0 {
            return;
        }
        if self.pooled_bytes + bytes > max_pooled_bytes() {
            self.warn_once(n, "put refused: DFPN_TT_POOL_BYTES");
            return;
        }
        // `iter_mut().find()` の借用を跨いで `warn_once` (&mut self) を呼べないので，
        // 添字を先に確定させてから触る．
        match self.buckets.iter().position(|(size, _)| *size == n) {
            Some(i) => {
                if self.buckets[i].1.len() >= Self::max_per_size(bytes) {
                    self.warn_once(n, "put refused: per-size budget");
                    return;
                }
                self.buckets[i].1.push(buf);
            }
            None => {
                if self.buckets.len() >= Self::MAX_BUCKETS {
                    self.warn_once(n, "put refused: MAX_BUCKETS");
                    return;
                }
                self.buckets.push((n, vec![buf]));
            }
        }
        self.pooled_bytes += bytes;
    }

    /// 要素数 `n` で保持しているバッファ本数 (テスト用)．
    #[cfg(test)]
    fn pooled_count(&self, n: usize) -> usize {
        self.buckets
            .iter()
            .find(|(size, _)| *size == n)
            .map_or(0, |(_, bufs)| bufs.len())
    }
}

static REGULAR_POOL: std::sync::Mutex<BufferPool<Entry>> = std::sync::Mutex::new(BufferPool::new());
static REP_POOL: std::sync::Mutex<BufferPool<RepEntry>> = std::sync::Mutex::new(BufferPool::new());

/// プールから借りる (lock が poison していれば借りずに新規確保へ落とす)．
fn pool_take<T: Clone>(
    pool: &std::sync::Mutex<BufferPool<T>>,
    n: usize,
    fill_value: &T,
) -> Option<Vec<T>> {
    pool.lock().ok()?.take(n, fill_value)
}

/// プールへ返す (poison していれば捨てる)．
fn pool_put<T: Clone>(pool: &std::sync::Mutex<BufferPool<T>>, buf: Vec<T>) {
    if let Ok(mut p) = pool.lock() {
        p.put(buf);
    }
}

/// 要素数 `n` で主 TT プールが保持している本数 (テスト用)．
#[cfg(test)]
fn regular_pooled_count(n: usize) -> usize {
    REGULAR_POOL.lock().map_or(0, |p| p.pooled_count(n))
}

/// 局面の記録を置く表．
pub(super) struct RegularTable {
    entries: Vec<Entry>,
    /// 使用中のスロット数．
    occupied: usize,
}

impl Drop for RegularTable {
    fn drop(&mut self) {
        pool_put(&REGULAR_POOL, std::mem::take(&mut self.entries));
    }
}

impl RegularTable {
    /// 間引きで基準を決めるときに見る記録の数．
    const SAMPLES: usize = 1 << 14;

    /// 要素数 `num_entries` (最低 1) の空の表を作る．
    ///
    /// 確保は [`BufferPool`] 経由で使い回す．返る内容は `vec![Entry::zeroed(); n]` と
    /// 同一なので探索は不変．
    pub(super) fn new(num_entries: usize) -> Self {
        let n = num_entries.max(1);
        // 全ゼロ値で初期化する — memset に畳まれ，`Entry::null()` の
        // 64 バイトパターン書き込みより実測 7.6 倍速い (537MB で 2.769s → 0.366s)．
        // 全ゼロを空 slot と読んでよい根拠は `Entry::zeroed` を参照．
        let null = Entry::zeroed();
        let entries = pool_take(&REGULAR_POOL, n, &null).unwrap_or_else(|| vec![null; n]);
        RegularTable {
            entries,
            occupied: 0,
        }
    }
    /// 保存可能要素数．
    pub(super) fn capacity(&self) -> usize {
        self.entries.len()
    }

    /// 半分以上埋まったか．これ以上詰めると，空きに当たるまでの走査が長くなる．
    pub(super) fn is_crowded(&self) -> bool {
        self.occupied * 2 >= self.capacity()
    }

    /// スロット `home` から，最初の空きの手前までの記録を順に返す (末尾の次は先頭へ戻る)．
    #[inline]
    fn run_from(&self, home: usize) -> impl Iterator<Item = &Entry> {
        let (front, back) = self.entries.split_at(home);
        back.iter().chain(front).take_while(|e| !e.is_null())
    }

    /// [`Self::run_from`] の書き換えられる版．
    #[inline]
    fn run_from_mut(&mut self, home: usize) -> impl Iterator<Item = &mut Entry> {
        let (front, back) = self.entries.split_at_mut(home);
        back.iter_mut().chain(front).take_while(|e| !e.is_null())
    }

    /// `board_key` と `hand` の記録を返す．無ければ空きに新しく作る．
    fn entry_for(&mut self, board_key: u64, hand: Hand) -> &mut Entry {
        let home = home_slot(board_key, self.capacity());
        let (front, back) = self.entries.split_at(home);
        let offset = back
            .iter()
            .chain(front)
            .position(|e| e.is_null() || e.is_for_hand(board_key, hand));
        let slot = match offset {
            Some(offset) => (home + offset) % self.capacity(),
            None => {
                // 空きが 1 つも無い．間引きが先に働くので普段は起きないが，起きたら
                // 最初の候補を捨てて使う (記録を失っても，読み直しになるだけ)．
                self.entries[home] = Entry::zeroed();
                self.occupied -= 1;
                home
            }
        };
        let entry = &mut self.entries[slot];
        if entry.is_null() {
            entry.init(board_key, hand);
            self.occupied += 1;
        }
        entry
    }

    /// 読んだ量が少ない方からおよそ半分の記録を捨て，残りを詰め直す．
    ///
    /// 詰み・不詰の結論は捨てない．詰み手順を復元するときに証明を辿り直すので，途中が
    /// 欠けると詰みを確かめられなくなる．
    pub(super) fn thin_out(&mut self) {
        // 読んだ量の代表値を等間隔に集める．
        let stride = (self.occupied / Self::SAMPLES).max(1);
        let mut amounts: Vec<SearchAmount> = self
            .entries
            .iter()
            .filter(|e| !e.is_null())
            .step_by(stride)
            .map(Entry::amount)
            .collect();
        if amounts.is_empty() {
            return;
        }
        let middle = amounts.len() / 2;
        let (_, &mut median, above) = amounts.select_nth_unstable(middle);
        // 桁あふれが近づいたら，残す記録の量を半分にして比を保つ．
        let near_overflow = above.iter().any(|&a| a > SearchAmount::MAX / 8);

        // もとから空いていたスロットの次から一周する．空きをまたいで置かれた記録は無いので，
        // どの記録も「本来の位置からそこまで」がすでに詰め直された状態で処理できる．
        let n = self.capacity();
        let gap = self.entries.iter().position(Entry::is_null).unwrap_or(0);
        for slot in (gap..n).chain(0..gap) {
            let mut entry = std::mem::replace(&mut self.entries[slot], Entry::zeroed());
            if entry.is_null() {
                continue;
            }
            if !entry.is_final() {
                if entry.amount() <= median {
                    self.occupied -= 1;
                    continue;
                }
                if near_overflow {
                    entry.halve_amount();
                }
            }
            let mut to = home_slot(entry.board_key(), n);
            while !self.entries[to].is_null() {
                to = (to + 1) % n;
            }
            self.entries[to] = entry;
        }
    }
}

/// 千日手の記録 1 件．`key == 0` は空き．
#[derive(Clone, Copy)]
struct RepEntry {
    /// 千日手に至った経路の鍵．
    key: u64,
    /// 戻った先の局面の深さ．
    depth: Depth,
    /// この手数までの探索に通用する．
    len: MateLen,
}

/// 千日手に至った経路を覚える，大きさの決まった表．
///
/// 表を半分ずつ「新しい方」と「古い方」に分けて使う．書き込みは必ず新しい方へ行い，
/// 新しい方が半分埋まったら，古い方を空にして役割を入れ替える．こうすると，どの記録も
/// 少なくとも 1 回の入れ替えを生き延び，件ごとの世代管理や詰め直しは要らない．
///
/// 記録を失っても誤った結論にはならない．千日手かどうかは探索中の経路を見て別に確かめて
/// いるので，読み直しが増えるだけである．
///
/// 経路の鍵が 0 になるのは root (千日手にならない) か，まれなハッシュ値の偶然だけなので，
/// 空きの印として使い，記録しない．
pub(super) struct RepetitionTable {
    slots: Vec<RepEntry>,
    /// 後ろ半分が新しい方か．
    young_is_back: bool,
    /// 新しい方に入っている件数．
    young_count: usize,
}

impl Drop for RepetitionTable {
    fn drop(&mut self) {
        pool_put(&REP_POOL, std::mem::take(&mut self.slots));
    }
}

impl RepetitionTable {
    /// 空きスロット．全ゼロなので初期化が memset で済む．
    const EMPTY: RepEntry = RepEntry {
        key: 0,
        depth: 0,
        len: MateLen::ZERO,
    };

    pub(super) fn new(size: usize) -> Self {
        // 片側に最低 2 スロット (1 件入れても空きが残る) を確保する．
        let size = size.max(4);
        RepetitionTable {
            slots: pool_take(&REP_POOL, size, &Self::EMPTY)
                .unwrap_or_else(|| vec![Self::EMPTY; size]),
            young_is_back: false,
            young_count: 0,
        }
    }

    /// (新しい方, 古い方) を返す．
    #[inline]
    fn halves_mut(&mut self) -> (&mut [RepEntry], &mut [RepEntry]) {
        let middle = self.slots.len() / 2;
        let (front, back) = self.slots.split_at_mut(middle);
        if self.young_is_back {
            (back, front)
        } else {
            (front, back)
        }
    }

    /// `half` の中で `key` があるスロット，無ければ置くべき空きスロットの番号．
    ///
    /// 片側は半分までしか埋めないので，必ず見つかる．
    #[inline]
    fn slot_in(half: &[RepEntry], key: u64) -> usize {
        let mut slot = home_slot(key, half.len());
        while half[slot].key != key && half[slot].key != 0 {
            slot = if slot + 1 == half.len() { 0 } else { slot + 1 };
        }
        slot
    }

    /// 経路 `path_key` が，深さ `depth` の局面へ戻る千日手になったことを記録する．
    ///
    /// 同じ手数の記録がすでにあれば，深い方へ戻るものを残す．
    pub(super) fn insert(&mut self, path_key: u64, depth: Depth, len: MateLen) {
        if path_key == 0 {
            return;
        }
        let (young, old) = self.halves_mut();
        let slot = Self::slot_in(young, path_key);
        let is_new = young[slot].key == 0;
        let previous = if is_new {
            old[Self::slot_in(old, path_key)]
        } else {
            young[slot]
        };
        let depth = if previous.key == path_key && previous.len == len {
            previous.depth.max(depth)
        } else {
            depth
        };
        young[slot] = RepEntry {
            key: path_key,
            depth,
            len,
        };
        let young_limit = young.len() / 2;
        if is_new {
            self.young_count += 1;
            if self.young_count >= young_limit {
                self.young_is_back = !self.young_is_back;
                self.young_count = 0;
                self.halves_mut().0.fill(Self::EMPTY);
            }
        }
    }

    /// 経路 `path_key` の千日手の記録のうち，`len` 手以内の探索に通用するものを返す．
    pub(super) fn find(&mut self, path_key: u64, len: MateLen) -> Option<(Depth, MateLen)> {
        if path_key == 0 {
            return None;
        }
        let (young, old) = self.halves_mut();
        let mut found = young[Self::slot_in(young, path_key)];
        if found.key == 0 {
            found = old[Self::slot_in(old, path_key)];
        }
        (found.key != 0 && found.len >= len).then_some((found.depth, found.len))
    }
}

/// 置換表を引く・書くときの局面の指定．
#[derive(Clone, Copy)]
pub(super) struct TtContext {
    /// 局面の表で最初に見るスロット．
    home: usize,
    path_key: u64,
    board_key: u64,
    hand: Hand,
    depth: Depth,
}

impl TtContext {
    #[inline]
    pub(super) fn board_key_hand(&self) -> (u64, Hand) {
        (self.board_key, self.hand)
    }
}

/// 置換表に残っている「この局面へ来る 1 手前の局面」([`TranspositionTable::known_parent`])．
pub(super) struct KnownParent {
    /// 1 手前の局面の盤面の鍵と，攻め方の持ち駒．
    pub(super) key_hand: (u64, Hand),
    /// 来た先の局面について，記録から分かる pn/dn の下限．
    pub(super) pn: PnDn,
    pub(super) dn: PnDn,
}

/// 局面の表と千日手の表を束ねたもの．
pub(super) struct TranspositionTable {
    regular: RegularTable,
    rep: RepetitionTable,
    gc_count: u64,
}

impl TranspositionTable {
    pub(super) fn new(num_entries: usize, rep_entries: usize) -> Self {
        TranspositionTable {
            regular: RegularTable::new(num_entries),
            rep: RepetitionTable::new(rep_entries),
            gc_count: 0,
        }
    }
    pub(super) fn capacity(&self) -> usize {
        self.regular.capacity()
    }

    /// これまでに実行した GC 回数 (診断用)．
    pub(super) fn gc_count(&self) -> u64 {
        self.gc_count
    }

    /// 局面の表が混んできたら間引く．戻り値は間引いたかどうか．
    ///
    /// 千日手の表は自分で古い記録を捨てるので，ここでは触らない．
    pub(super) fn maybe_collect_garbage(&mut self) -> bool {
        let crowded = self.regular.is_crowded();
        if crowded {
            self.regular.thin_out();
            self.gc_count += 1;
        }
        crowded
    }

    /// `board_key` と `hand` の局面へ，以前の探索がどこから来たかを記録から推し量る．
    ///
    /// 持ち駒が違う記録も，通用する向き ([`Entry::refine`] と同じ) なら使う．pn か dn の
    /// 下限を引き上げた記録のうち，その時点で大きい方を引き上げたものの 1 手前を答えにする．
    /// 持ち駒が違う記録の 1 手前は，差の分だけ持ち駒をずらして読み替える．
    pub(super) fn known_parent(&self, board_key: u64, hand: Hand) -> Option<KnownParent> {
        const PN: usize = 0;
        const DN: usize = 1;
        let mut bound: [PnDn; 2] = [1, 1];
        let mut parent = None;
        let home = home_slot(board_key, self.regular.capacity());
        for e in self.regular.run_from(home).filter(|e| e.is_for(board_key)) {
            let recorded = e.get_hand();
            let usable = [
                (PN, hand_gte(&recorded, &hand), e.pn()),
                (DN, hand_gte(&hand, &recorded), e.dn()),
            ];
            for (side, carries, value) in usable {
                if !carries || value <= bound[side] {
                    continue;
                }
                bound[side] = value;
                let came_from = e.get_parent_hand();
                if came_from != NULL_HAND && (parent.is_none() || value > bound[1 - side]) {
                    parent = Some((
                        e.parent_board_key(),
                        shift_hand(came_from, &recorded, &hand),
                    ));
                }
            }
        }
        parent.map(|key_hand| KnownParent {
            key_hand,
            pn: bound[PN],
            dn: bound[DN],
        })
    }

    /// 局面を指定して，引く・書くための情報をまとめる．
    pub(super) fn context(
        &self,
        path_key: u64,
        board_key: u64,
        hand: Hand,
        depth: Depth,
    ) -> TtContext {
        TtContext {
            home: home_slot(board_key, self.regular.capacity()),
            path_key,
            board_key,
            hand,
            depth,
        }
    }

    /// `ctx` の cluster 先頭 cache line を投機的に prefetch する (memory latency hiding)．
    ///
    /// TT は ~8M entry × 64B = ~512MB と L3 を遥かに超え，`look_up` の cluster 先頭アクセスは
    /// ほぼ DRAM miss になる (= tt_lookup phase が memory-bound な理由)．[`entry::Entry`]
    /// は `#[repr(C, align(64))]` で **ちょうど 1 cache line** に収めてあるため，この 1 line の
    /// prefetch で cluster 先頭 entry 全体が載る．child loop では [`Self::context`] の直後・`look_up` 前に
    /// dom_path / path_depths の flat path 走査が入るため，prefetch を発行すると DRAM fetch が
    /// それらと重なり latency を一部隠せる．**純粋な hint で探索結果に影響しない** (search-invariant)．
    /// x86_64 以外では no-op．
    #[inline]
    pub(super) fn prefetch(&self, ctx: &TtContext) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            // home は home_slot で [0, len) に収まる．
            let ptr = self.regular.entries.as_ptr().add(ctx.home) as *const i8;
            core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(ptr);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = ctx;
    }

    /// 局面 `ctx` を「`len` 手以内で詰むか」の問いで引く．
    ///
    /// 戻り値の 2 つ目は，今より浅いところで書かれた pn/dn を使ったか ([`Bounds::stale`])．
    /// この局面の記録が無ければ `eval` の pn/dn を使い，初めて訪れた局面として返す．
    pub(super) fn look_up<F: FnOnce() -> (PnDn, PnDn)>(
        &mut self,
        ctx: &TtContext,
        len: MateLen,
        eval: F,
    ) -> (SearchResult, bool) {
        let mut known = Bounds::UNKNOWN;
        let mut amount: SearchAmount = 1;
        let mut visited: Option<BitSet64> = None;

        for e in self.regular.run_from_mut(ctx.home) {
            if !e.is_for(ctx.board_key) || !e.refine(&ctx.hand, ctx.depth, len, &mut known) {
                continue;
            }
            amount = amount.max(e.amount());
            if known.pn == 0 || known.dn == 0 {
                let proven = known.pn == 0;
                let plies = if proven {
                    e.proven_len()
                } else {
                    e.disproven_len()
                };
                let result = SearchResult::make_final(proven, e.get_hand(), plies, amount);
                return (result, known.stale);
            }
            if e.get_hand() == ctx.hand {
                if e.is_possible_repetition() {
                    if let Some((back_to, plies)) = self.rep.find(ctx.path_key, len) {
                        let result =
                            SearchResult::make_repetition(ctx.hand, plies, amount, back_to);
                        return (result, known.stale);
                    }
                }
                visited = Some(e.sum_mask());
            }
        }

        let result = match visited {
            Some(sum_mask) => SearchResult::make_unknown(known.pn, known.dn, len, amount, sum_mask),
            None => {
                let (pn, dn) = eval();
                SearchResult::make_first_visit(known.pn.max(pn), known.dn.max(dn), len, amount)
            }
        };
        (result, known.stale)
    }

    /// 局面 `ctx` の探索結果を書き込む．`parent` は 1 手前の局面．
    ///
    /// 詰み・不詰は，局面の持ち駒ではなく結論が成り立つ境目の持ち駒 (`result.hand()`) で
    /// 記録し，より多くの局面に通用させる．
    pub(super) fn store(&mut self, ctx: &TtContext, result: SearchResult, parent: (u64, Hand)) {
        let concluded = result.is_final() && !result.is_repetition();
        let hand = if concluded { result.hand() } else { ctx.hand };
        let entry = self.regular.entry_for(ctx.board_key, hand);
        if result.is_repetition() {
            entry.set_possible_repetition();
            self.rep
                .insert(ctx.path_key, result.repetition_start(), result.len());
        } else if result.pn() == 0 {
            entry.update_proven(result.len(), result.amount());
        } else if result.dn() == 0 {
            entry.update_disproven(result.len(), result.amount());
        } else {
            entry.update_unknown(
                ctx.depth,
                result.pn(),
                result.dn(),
                result.amount(),
                result.sum_mask(),
                parent.0,
                parent.1,
            );
        }
    }
}

/// 持ち駒 `hand` を，`from` から `to` への増減と同じだけずらす (0 枚から上限までに収める)．
fn shift_hand(hand: Hand, from: &Hand, to: &Hand) -> Hand {
    std::array::from_fn(|kind| {
        let limit = crate::types::PieceType::MAX_HAND_COUNT[kind];
        (hand[kind] + to[kind])
            .saturating_sub(from[kind])
            .min(limit)
    })
}

#[cfg(test)]
mod tests {
    use super::entry::NULL_HAND;
    use super::*;
    use crate::types::HAND_KINDS;

    fn hand(pawns: u8) -> Hand {
        let mut h = [0u8; HAND_KINDS];
        h[0] = pawns;
        h
    }
    fn null_parent() -> (u64, Hand) {
        (0, NULL_HAND)
    }
    const BK: u64 = 0xABCD_1234_5678_9ABC;

    /// プールから再利用したバッファが **全 null で返る**ことを保証する．
    ///
    /// ここが破れると前の局面の探索結果が次の局面の TT に生き残り，`look_up` が
    /// 他局面の pn/dn を返して**偽証明を出しうる** (soundness 違反)．確保経路を
    /// 使い回しへ変えた以上，これは回帰テストで固定しておく必要がある．
    #[test]
    fn pooled_buffer_comes_back_null() {
        const N: usize = 1024;
        // 1 本目: エントリを書き込んでから drop してプールへ返す．
        {
            let mut tt = TranspositionTable::new(N, N);
            let q = tt.context(0x33, BK, hand(3), 2);
            tt.store(
                &q,
                SearchResult::make_unknown(11, 13, MateLen::from_len(6), 4, BitSet64::full()),
                null_parent(),
            );
            let (r, _) = tt.look_up(&q, MateLen::from_len(6), || (1, 1));
            assert_eq!((r.pn(), r.dn()), (11, 13), "前提: 1 本目には書けている");
        }
        // 2 本目: 同サイズなのでプールのバッファが回ってくる．
        let mut tt = TranspositionTable::new(N, N);
        assert!(
            tt.regular.entries.iter().all(|e| e.is_null()),
            "再利用したバッファに前の探索の entry が残っている"
        );
        // 同じ query が「初回訪問」として seed 値を返す (= 前回の 11/13 が消えている)．
        let q = tt.context(0x33, BK, hand(3), 2);
        let (r, _) = tt.look_up(&q, MateLen::from_len(6), || (2, 5));
        assert_eq!((r.pn(), r.dn()), (2, 5));
        assert!(r.is_first_visit());
    }

    /// leaf-mate 相当の小さい TT を大量に作っても，root dfpn 相当の大きい TT が
    /// プールから追い出されないことを保証する．
    ///
    /// **なぜ要るか**: 本数だけで上限を掛けた実装では，探索中に何度も作られる小
    /// バッファが枠を埋め，solve の最後に drop される大 TT が弾かれる．探索結果は
    /// 正しいままなので既存のテストは一切落ちず，**確保コストだけが静かに戻る** —
    /// 壁時計を見ない限り検出できない退行になるので，ここで固定する．
    #[test]
    fn small_allocations_do_not_evict_the_large_buffer() {
        // 他のテストとバケットを共有しないサイズを使う (プールはプロセス共有)．
        const LARGE: usize = 8191;
        const SMALL: usize = 97;

        // production の順序を再現する: leaf-mate が探索の**途中**で小 TT を大量に
        // 作って捨て，root dfpn の大 TT が返るのは solve の**最後**．したがって
        // 大 TT は「すでに埋まったプール」へ返ることになる．
        for _ in 0..64 {
            drop(TranspositionTable::new(SMALL, SMALL));
        }
        drop(TranspositionTable::new(LARGE, LARGE));

        assert_eq!(
            regular_pooled_count(LARGE),
            1,
            "小バッファが大 TT をプールから追い出した (固定費が戻る)"
        );
        assert!(
            regular_pooled_count(SMALL)
                <= BufferPool::<Entry>::max_per_size(SMALL * std::mem::size_of::<Entry>()),
            "1 サイズあたりの保持本数を超えている"
        );
    }

    #[test]
    fn unknown_roundtrip() {
        let mut tt = TranspositionTable::new(1024, 1024);
        let q = tt.context(0x11, BK, hand(2), 5);
        // 初回 LookUp: エントリ無し => eval seed．
        let (r0, _) = tt.look_up(&q, MateLen::from_len(10), || (4, 6));
        assert_eq!((r0.pn(), r0.dn()), (4, 6));
        assert!(r0.is_first_visit());

        // 書き込み後の LookUp で pn/dn/sum_mask を復元．
        let mut sm = BitSet64::full();
        sm.reset(2);
        let stored = SearchResult::make_unknown(7, 9, MateLen::from_len(10), 3, sm);
        tt.store(&q, stored, null_parent());
        let (r1, _) = tt.look_up(&q, MateLen::from_len(10), || (1, 1));
        assert_eq!((r1.pn(), r1.dn()), (7, 9));
        assert!(!r1.is_first_visit());
        assert!(!r1.sum_mask().test(2));
    }

    #[test]
    fn proven_len_aware_roundtrip() {
        let mut tt = TranspositionTable::new(1024, 1024);
        let q = tt.context(0x22, BK, hand(1), 3);
        // まず探索中 (unknown pn=3,dn=5) を格納し，その後 len=8 で詰みを格納する (実探索の順序)．
        tt.store(
            &q,
            SearchResult::make_unknown(3, 5, MateLen::from_len(8), 1, BitSet64::full()),
            null_parent(),
        );
        tt.store(
            &q,
            SearchResult::make_final(true, hand(1), MateLen::from_len(8), 2),
            null_parent(),
        );

        // len>=8 で LookUp => proven (len-aware: 探索 len が proven_len 以上)．
        let (r, _) = tt.look_up(&q, MateLen::from_len(9), || (1, 1));
        assert!(r.is_final());
        assert_eq!(r.pn(), 0);

        // len<8 では proven にならず，格納済 unknown pn/dn (3,5) を返す (eval seed は呼ばれない)．
        let (r2, _) = tt.look_up(&q, MateLen::from_len(5), || (99, 99));
        assert!(!r2.is_final());
        assert_eq!((r2.pn(), r2.dn()), (3, 5));
    }

    #[test]
    fn cross_hand_superior_lookup() {
        let mut tt = TranspositionTable::new(1024, 1024);
        // hand=1 で len=8 詰みを格納．
        let q1 = tt.context(0x33, BK, hand(1), 3);
        tt.store(
            &q1,
            SearchResult::make_final(true, hand(1), MateLen::from_len(8), 1),
            null_parent(),
        );
        // 同 board・hand=3 (優等) で LookUp => 優等局面として詰み．
        let q3 = tt.context(0x33, BK, hand(3), 3);
        let (r, _) = tt.look_up(&q3, MateLen::from_len(10), || (1, 1));
        assert!(r.is_final());
        assert_eq!(r.pn(), 0); // cross-hand proven
    }

    #[test]
    fn repetition_roundtrip() {
        let mut tt = TranspositionTable::new(1024, 1024);
        let q = tt.context(0x44, BK, hand(2), 7);
        // 千日手結果 (dn=0, rep_start=2) を格納．
        let rep = SearchResult::make_repetition(hand(2), MateLen::from_len(0), 1, 2);
        tt.store(&q, rep, null_parent());
        // LookUp は rep flag + rep_table.Contains で千日手を返す (len <= 記録 len)．
        let (r, _) = tt.look_up(&q, MateLen::from_len(0), || (1, 1));
        assert!(r.is_final());
        assert_eq!(r.dn(), 0);
        assert!(r.is_repetition());
        assert_eq!(r.repetition_start(), 2);
    }

    #[test]
    fn repetition_survives_one_turnover_and_keeps_the_deeper_target() {
        let mut rep = RepetitionTable::new(64); // 片側 32，16 件で入れ替え
        let plies = MateLen::from_len(5);
        rep.insert(1 << 20, 3, plies);
        rep.insert(1 << 20, 2, plies);
        assert_eq!(rep.find(1 << 20, plies), Some((3, plies)));
        for k in 1..16u64 {
            rep.insert(k << 27, 0, plies);
        }
        assert_eq!(
            rep.find(1 << 20, plies),
            Some((3, plies)),
            "1 回目の入れ替え後"
        );
        rep.insert(1 << 20, 1, plies);
        assert_eq!(
            rep.find(1 << 20, plies),
            Some((3, plies)),
            "古い方の記録も見る"
        );
        for k in 16..48u64 {
            rep.insert(k << 27 | k, 0, plies);
        }
        assert_eq!(rep.find(1 << 20, plies), None, "2 回入れ替わると消える");
        rep.insert(7, 4, plies);
        assert_eq!(
            rep.find(7, MateLen::from_len(6)),
            None,
            "長い探索には通用しない"
        );
    }

    #[test]
    fn thinning_keeps_conclusions_and_reachability() {
        const N: usize = 1024;
        let mut tt = TranspositionTable::new(N, N);
        // 前半のスロットへ固めて置き，ずれが連なる状態を作る．
        let key = |i: u64| (i.wrapping_mul(0x9E37_79B9) & 0x3FFF_FFFF) | (i << 32);
        for i in 0..600u64 {
            let ctx = tt.context(0, key(i), hand(1), 1);
            let result = if i % 5 == 0 {
                SearchResult::make_final(true, hand(1), MateLen::from_len(3), 1)
            } else {
                let amount = i as SearchAmount + 1;
                SearchResult::make_unknown(2, 3, MateLen::UNLIMITED, amount, BitSet64::full())
            };
            tt.store(&ctx, result, null_parent());
        }
        assert!(tt.maybe_collect_garbage());
        assert!(!tt.maybe_collect_garbage(), "間引いた後は混んでいない");
        let alive = tt.regular.entries.iter().filter(|e| !e.is_null()).count();
        assert_eq!(alive, tt.regular.occupied);
        let mut reached = 0;
        for i in 0..600u64 {
            let ctx = tt.context(0, key(i), hand(1), 1);
            let (r, _) = tt.look_up(&ctx, MateLen::UNLIMITED, || (1, 1));
            assert!(i % 5 != 0 || r.pn() == 0, "結論は残る");
            reached += usize::from(!r.is_first_visit());
        }
        assert!(reached < 600);
        assert_eq!(reached, alive, "残した記録はすべて引ける");
    }

    #[test]
    fn distinct_boards_do_not_collide() {
        let mut tt = TranspositionTable::new(1024, 1024);
        let qa = tt.context(0x1, 0xAAAA, hand(1), 1);
        let qb = tt.context(0x2, 0xBBBB, hand(1), 1);
        tt.store(
            &qa,
            SearchResult::make_unknown(5, 5, MateLen::from_len(10), 1, BitSet64::full()),
            null_parent(),
        );
        // 別 board は first visit のまま (eval seed)．
        let (rb, _) = tt.look_up(&qb, MateLen::from_len(10), || (2, 3));
        assert!(rb.is_first_visit());
        assert_eq!((rb.pn(), rb.dn()), (2, 3));
    }
}

#[cfg(test)]
mod warm_tests {
    use super::regular_pooled_count;

    /// [`crate::dfpn::warm_tt_pool`] が該当サイズのバケットを埋める．
    ///
    /// USI `isready` から呼んで初手の first-touch を前払いする機構なので，
    /// **温めたサイズと実際に要求されるサイズが一致すること**が要 —
    /// プールはサイズ別バケットなので，式がずれると warm は静かに空振りし
    /// 初手のコストがそのまま残る (症状が出ないので気づけない)．
    ///
    /// プールはプロセス global なので，他テストと衝突しない要素数を選ぶ．
    #[test]
    fn test_warm_tt_pool_populates_matching_bucket() {
        // size = clamp(NODES * 2, 1<<18, 1<<23) = 600_000
        const NODES: u64 = 300_000;
        const SIZE: usize = 600_000;
        const {
            assert!(
                SIZE > (1 << 18) && SIZE < (1 << 23),
                "clamp に掛からない前提"
            )
        };

        assert_eq!(
            regular_pooled_count(SIZE),
            0,
            "前提: このサイズはまだプールに無い",
        );

        crate::dfpn::warm_tt_pool(NODES);

        assert!(
            regular_pooled_count(SIZE) > 0,
            "warm 後は同じサイズのバケットがプールに載っていること",
        );
    }
}
