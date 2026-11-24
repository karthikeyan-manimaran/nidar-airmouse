"""Arena grid labelling (pure python, no ROS).

The SLAM "map" frame has an arbitrary origin/yaw (it is whatever the flight
controller EKF had when slam_toolbox started).  So the arena grid is defined
relative to the *launch pose*:

    launch frame: origin = drone position at mission start,
                  +x = drone heading at mission start (facing into the maze)
                  +y = left of that.

The operator tells the system (in config, during the 5 min setup) which grid
cell the launch point is in and where in that cell it sits.  Then every map
point maps to a grid box label like "C4" (column letter, 1-based row number).
"""
import math
from dataclasses import dataclass


def col_label(col: int) -> str:
    """0 -> A, 25 -> Z, 26 -> AA ..."""
    s = ""
    col += 1
    while col > 0:
        col, rem = divmod(col - 1, 26)
        s = chr(ord("A") + rem) + s
    return s


@dataclass
class ArenaGrid:
    cell_size: float = 1.0
    start_col: int = 0               # 0-based column of the cell containing the launch point
    start_row: int = 0               # 0-based row of that cell
    start_off_x: float = 0.5         # launch point inside its cell, metres from cell corner
    start_off_y: float = 0.5         #   (measured along grid col / row axes)
    grid_yaw: float = 0.0            # rad: grid column axis direction relative to launch +x
    flip_rows: bool = False          # True if row numbers increase to the RIGHT of the column axis
    # launch pose in the map frame (set at mission start)
    origin_x: float = 0.0
    origin_y: float = 0.0
    origin_yaw: float = 0.0

    def set_origin(self, x: float, y: float, yaw: float) -> None:
        self.origin_x, self.origin_y, self.origin_yaw = x, y, yaw

    def map_to_grid_xy(self, x: float, y: float):
        """Map-frame point -> metric arena coordinates (column axis, row axis)."""
        dx, dy = x - self.origin_x, y - self.origin_y
        a = -(self.origin_yaw + self.grid_yaw)
        ca, sa = math.cos(a), math.sin(a)
        gx = ca * dx - sa * dy
        gy = sa * dx + ca * dy
        if self.flip_rows:
            gy = -gy
        return (self.start_col * self.cell_size + self.start_off_x + gx,
                self.start_row * self.cell_size + self.start_off_y + gy)

    def cell_of(self, x: float, y: float):
        gx, gy = self.map_to_grid_xy(x, y)
        return int(math.floor(gx / self.cell_size)), int(math.floor(gy / self.cell_size))

    def label_of(self, x: float, y: float) -> str:
        col, row = self.cell_of(x, y)
        if col < 0 or row < 0:
            return "OUT"
        return f"{col_label(col)}{row + 1}"

    def grid_xy_to_map(self, X: float, Y: float):
        """Inverse of map_to_grid_xy: metric arena coords -> map frame."""
        gx = X - (self.start_col * self.cell_size + self.start_off_x)
        gy = Y - (self.start_row * self.cell_size + self.start_off_y)
        if self.flip_rows:
            gy = -gy
        a = self.origin_yaw + self.grid_yaw
        ca, sa = math.cos(a), math.sin(a)
        return (self.origin_x + ca * gx - sa * gy, self.origin_y + sa * gx + ca * gy)

    def cell_center_map(self, col: int, row: int):
        """Map-frame centre of grid box (col,row)."""
        return self.grid_xy_to_map((col + 0.5) * self.cell_size, (row + 0.5) * self.cell_size)


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi
