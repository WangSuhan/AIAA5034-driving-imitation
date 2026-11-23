"""A real two-exit Y junction built from native MetaDrive road primitives.

The upstream OutFork ('F') currently raises ValueError, so it cannot be used.
This registered block supplies two symmetric diverging curved single-lane exits.
"""
import numpy as np
from metadrive.component.algorithm.blocks_prob_dist import PGBlockDistConfig
from metadrive.component.pg_space import ParameterSpace, BlockParameterSpace
from metadrive.component.pgblock.pg_block import PGBlock
from metadrive.component.pgblock.create_pg_block_utils import create_bend_straight
from metadrive.component.road_network import Road
from metadrive.constants import PGLineType


class YFork(PGBlock):
    ID = "Q"  # 'Y' is reserved by MetaDrive's native Split bottleneck.
    SOCKET_NUM = 2
    PARAMETER_SPACE = ParameterSpace(BlockParameterSpace.CURVE)

    def _try_plug_into_previous_block(self):
        radius = float(self.np_random.uniform(25, 40))
        angle = float(self.np_random.uniform(30, 45))
        for branch, direction in enumerate((False, True)):
            self.set_part_idx(branch)
            curve, straight = create_bend_straight(
                self.positive_basic_lane, 65., radius, np.deg2rad(angle), direction,
                width=self.lane_width, line_types=(PGLineType.BROKEN, PGLineType.BROKEN),
            )
            start = self.pre_block_socket.positive_road.end_node
            middle, end = self.add_road_node(), self.add_road_node()
            self.block_network.add_lane(start, middle, curve)
            self.block_network.add_lane(middle, end, straight)
            self.add_sockets(self.create_socket_from_positive_road(Road(middle, end)))
        return True


class YForkDistribution(PGBlockDistConfig):
    @classmethod
    def get_block(cls, block_id, version="v2"):
        if block_id == "Q":
            return YFork
        return super().get_block(block_id, version)
