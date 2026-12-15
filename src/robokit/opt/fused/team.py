"""A fused problem's launch layout: what its variable and terms need, its `TeamPolicy` (a backend's `team_policy`)."""

from dataclasses import dataclass
from typing import Callable, Optional, Tuple


@dataclass(frozen=True)
class Shape:
    """What the variable declares: a block's entries (a lane each), its shared entries, and a chain of blocks."""

    entries: int  # a block's entries, a lane each
    shared: int = 0  # the entries every lane of a block shares (a floating base's six), in slots after them
    order: Tuple[int, ...] = ()  # fused entry i (entries, then shared) as tangent entry ``order[i]``
    folds: Tuple[int, ...] = ()  # each extra lane's entry, its column folded into it (lanes after the entries')
    blocks: int = 0  # a chain's blocks (0: one block)
    width: int = 0  # a chain block's lanes, fixed by the variable (0: the policy's)
    threads: int = 0  # a chain's lanes, its blocks' (0: one block)


@dataclass(frozen=True)
class Team:
    """One problem's lanes: W a block's, T a copy's, G the problem's (N = G // T copies), `slots` a launch block's."""

    width: int
    threads: int
    size: int
    slots: int
    window: Tuple[int, int, int] = (1, 0, 1)  # a window's own blocks, its halo blocks on each side, the windows


@dataclass(frozen=True)
class Needs:
    """What a term needs of a team policy, known before any build."""

    items: Callable[[int], int]  # its items at block width W; 0: none (it runs alike on every copy)
    scratch: Callable[[Team], Tuple[int, int]]  # shared (vec4s, ints) a W-lane group needs
    reach: int = 0  # blocks on each side a block's rows read: a window's halo, and a chain's band
    min_width: int = 1  # lanes a block wants (its functions own one link, contact or pair a lane), up to its top
    max_width: int = 1024  # lanes its collectives may span (32: a warp's shuffles)


@dataclass(frozen=True)
class Place:
    """A term's part of the team policy: its first shared vec4 and int, and its first copy (its own rows')."""

    scratch: Tuple[int, int]
    first_copy: int


@dataclass(frozen=True)
class TeamPolicy:
    """Where a problem's entries and terms sit on its lanes: everything the kernels and term builds read."""

    shape: Shape
    team: Team
    block: int  # a launch block's threads, max(32, G) (CPU: 1)
    band: Optional[int]  # a chain's staged JᵀJ half-bandwidth in entries (step launches); None: none
    band_at: int  # the staged band's first float in the shared vec4s
    scratch: Tuple[int, int]  # shared vec4s and ints a launch block's
    places: Tuple[Place, ...]  # each term's
    order: Tuple[int, ...]  # fused entry k * stride + lane as tangent entry (-1: none)
    stride: int  # a slot's entries

    @property
    def tangent_dim(self) -> int:
        return len(self.order)


@dataclass(frozen=True)
class Limits:
    """The device's: opt-in shared memory a launch block, SMs, and a block's most threads (rule 3)."""

    shared: int
    sms: int
    block: int = 512
