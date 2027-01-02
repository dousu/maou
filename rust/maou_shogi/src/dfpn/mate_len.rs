//! 詰み・不詰の手数と，探索に使える残り手数を表す型．
//!
//! 探索は各ノードへ「あと何手以内の詰みを探すか」を渡し，1 手進むごとに 1 減らす．
//! 置換表は同じ型で「何手で詰むか」「何手までは詰まないか」を覚える．

/// 手数無制限を表す値．この値以上は「無制限」として扱い，いくら減らしても下回らない．
///
/// 探索の深さの上限も兼ねる ([`super::solver::PATH_CAPACITY`] より十分大きい)．
pub(super) const UNLIMITED_PLIES: u32 = 4000;

/// 手数．手数そのものを符号付きで持つ (`-1` は「0 手の詰みすら許さない」= 予算切れ)．
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct MateLen(i16);

impl MateLen {
    /// 0 手 (すでに詰んでいる)．
    pub(super) const ZERO: Self = Self(0);
    /// 手数無制限．
    pub(super) const UNLIMITED: Self = Self(UNLIMITED_PLIES as i16);
    /// どの手数よりも短い値．予算を使い切った状態と，「不詰がまだ分かっていない」の初期値に使う．
    pub(super) const BELOW_ZERO: Self = Self(-1);
    /// 無制限よりも長い値．「詰みがまだ見つかっていない」の初期値に使う．
    pub(super) const BEYOND_UNLIMITED: Self = Self(UNLIMITED_PLIES as i16 + 1);

    /// `plies` 手．
    #[inline]
    pub(super) const fn from_len(plies: u32) -> Self {
        Self(plies as i16)
    }

    /// 手数を返す．[`Self::BELOW_ZERO`] は 0 とみなす．
    #[inline]
    pub(super) const fn len(self) -> u32 {
        if self.0 < 0 {
            0
        } else {
            self.0 as u32
        }
    }

    /// `plies` 手長くする．
    #[inline]
    pub(super) const fn longer_by(self, plies: u16) -> Self {
        Self(self.0.saturating_add_unsigned(plies))
    }

    /// `plies` 手短くする．
    ///
    /// 無制限は無制限のまま変わらない．有限の手数は [`Self::BELOW_ZERO`] で止める．
    /// ここで折り返して大きな値になると，手数を使い切ったノードが無制限に読めることになり，
    /// 最短手数を確かめる探索が手数を超えた偽の詰みを返してしまう．
    #[inline]
    pub(super) const fn shorter_by(self, plies: u16) -> Self {
        let floor = if self.0 >= Self::UNLIMITED.0 {
            Self::UNLIMITED.0
        } else {
            Self::BELOW_ZERO.0
        };
        let shortened = self.0.saturating_sub_unsigned(plies);
        Self(if shortened < floor { floor } else { shortened })
    }
}

impl std::fmt::Debug for MateLen {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}手", self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn len_returns_plies_and_treats_below_zero_as_zero() {
        for plies in [0, 1, 33, UNLIMITED_PLIES] {
            assert_eq!(MateLen::from_len(plies).len(), plies);
        }
        assert_eq!(MateLen::BELOW_ZERO.len(), 0);
    }

    #[test]
    fn sentinels_sit_outside_the_ordinary_range() {
        let ascending = [
            MateLen::BELOW_ZERO,
            MateLen::ZERO,
            MateLen::from_len(1),
            MateLen::from_len(33),
            MateLen::UNLIMITED,
            MateLen::BEYOND_UNLIMITED,
        ];
        assert!(ascending.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn unlimited_never_becomes_finite() {
        assert_eq!(MateLen::UNLIMITED.shorter_by(1), MateLen::UNLIMITED);
        assert_eq!(MateLen::UNLIMITED.shorter_by(u16::MAX), MateLen::UNLIMITED);
        assert_eq!(MateLen::BEYOND_UNLIMITED.shorter_by(1), MateLen::UNLIMITED);
    }

    #[test]
    fn finite_length_stops_just_below_zero() {
        assert_eq!(MateLen::from_len(33).shorter_by(1), MateLen::from_len(32));
        assert_eq!(MateLen::ZERO.shorter_by(1), MateLen::BELOW_ZERO);
        assert_eq!(MateLen::from_len(1).shorter_by(5), MateLen::BELOW_ZERO);
    }

    #[test]
    fn longer_by_adds_plies() {
        assert_eq!(MateLen::from_len(10).longer_by(1), MateLen::from_len(11));
        assert_eq!(MateLen::BELOW_ZERO.longer_by(1), MateLen::ZERO);
        assert!(MateLen::UNLIMITED.longer_by(1) > MateLen::UNLIMITED);
    }
}
