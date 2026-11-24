std_msgs/Header header
# IDLE TAKEOFF EXPLORE RETURN LAND DONE ABORTED
string state
string detail
float32 elapsed_s
float32 time_limit_s
float32 battery_pct
uint8 survivors_found
float32 explored_area_m2
uint16 frontiers_remaining
bool slam_ok
string drone_cell
geometry_msgs/Point drone_position
