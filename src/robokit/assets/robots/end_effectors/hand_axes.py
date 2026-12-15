"""Each hand's semantic axes, by asset module and side, importable without fetching the hand's files."""

from robokit.utils.ee_coord_utils import HandCoordinateSpec


ABILITY_HAND_RIGHT = HandCoordinateSpec(
    palm_forward_axis="y", four_fingers_up_axis="z", mount_point_xyz=(0.0, 0.0, -0.008)
)
ABILITY_HAND_LEFT = HandCoordinateSpec(
    palm_forward_axis="y", four_fingers_up_axis="z", mount_point_xyz=(0.0, 0.0, -0.008)
)
ALLEGRO_HAND_RIGHT = HandCoordinateSpec(palm_forward_axis="x", four_fingers_up_axis="z")
ALLEGRO_HAND_LEFT = HandCoordinateSpec(palm_forward_axis="x", four_fingers_up_axis="z")
INSPIRE_HAND_RIGHT = HandCoordinateSpec(
    palm_forward_axis="x", four_fingers_up_axis="z", mount_point_xyz=(0.0, 0.0, 0.004)
)
INSPIRE_HAND_LEFT = HandCoordinateSpec(
    palm_forward_axis="x", four_fingers_up_axis="z", mount_point_xyz=(0.0, 0.0, 0.004)
)
INSPIRE_HAND_BASE_RIGHT = HandCoordinateSpec(palm_forward_axis="-x", four_fingers_up_axis="-y")  # `hand_base_link`'s
INSPIRE_HAND_BASE_LEFT = HandCoordinateSpec(palm_forward_axis="-x", four_fingers_up_axis="-y")
LEAP_HAND_RIGHT = HandCoordinateSpec(palm_forward_axis="x", four_fingers_up_axis="z")
LEAP_HAND_LEFT = HandCoordinateSpec(palm_forward_axis="x", four_fingers_up_axis="z")
PAXINI_HAND_RIGHT = HandCoordinateSpec(palm_forward_axis="x", four_fingers_up_axis="z")
PAXINI_HAND_LEFT = HandCoordinateSpec(palm_forward_axis="x", four_fingers_up_axis="z")
PAXINI_HAND_PALM_RIGHT = HandCoordinateSpec(palm_forward_axis="z", four_fingers_up_axis="x")  # `right_palm_link`'s
PAXINI_HAND_PALM_LEFT = HandCoordinateSpec(palm_forward_axis="z", four_fingers_up_axis="x")  # `left_palm_link`'s
SCHUNK_HAND_RIGHT = HandCoordinateSpec(palm_forward_axis="y", four_fingers_up_axis="z")
SCHUNK_HAND_LEFT = HandCoordinateSpec(palm_forward_axis="y", four_fingers_up_axis="z")
SHADOW_HAND_RIGHT = HandCoordinateSpec(palm_forward_axis="-y", four_fingers_up_axis="z")
SHADOW_HAND_LEFT = HandCoordinateSpec(palm_forward_axis="-y", four_fingers_up_axis="z")
SHARPA_HAND_RIGHT = HandCoordinateSpec(palm_forward_axis="x", four_fingers_up_axis="z")
SHARPA_HAND_LEFT = HandCoordinateSpec(palm_forward_axis="x", four_fingers_up_axis="z")
WUJI_HAND_RIGHT = HandCoordinateSpec(palm_forward_axis="x", four_fingers_up_axis="z")
WUJI_HAND_LEFT = HandCoordinateSpec(palm_forward_axis="x", four_fingers_up_axis="z")
WUJI_HAND_2_2_RIGHT = HandCoordinateSpec(palm_forward_axis="y", four_fingers_up_axis="-z")
WUJI_HAND_2_2_LEFT = HandCoordinateSpec(palm_forward_axis="-y", four_fingers_up_axis="-z")
XHAND_RIGHT = HandCoordinateSpec(palm_forward_axis="y", four_fingers_up_axis="-z", mount_point_xyz=(0.0, 0.0, 0.008))
XHAND_LEFT = HandCoordinateSpec(palm_forward_axis="-y", four_fingers_up_axis="-z", mount_point_xyz=(0.0, 0.0, 0.008))
