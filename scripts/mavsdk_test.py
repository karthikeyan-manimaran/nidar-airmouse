#!/usr/bin/env python3
"""MAVSDK connection test (like the Holybro baseboard guide's telemetry example).

    python3 ~/nidar/scripts/mavsdk_test.py                       # serial TELEM2 -> /dev/ttyTHS0 @ 921600
    python3 ~/nidar/scripts/mavsdk_test.py serial:///dev/ttyTHS0:921600

On this Orin (JetPack 5) the Pixhawk TELEM2 port is /dev/ttyTHS0 - Holybro's JetPack 6
guide calls the same UART /dev/ttyTHS1.  Stop MAVROS / nidar first: only one program can
use the serial port.  Prints connection, firmware, flight mode, health, position, battery.
"""
import asyncio
import sys

from mavsdk import System

URL = sys.argv[1] if len(sys.argv) > 1 else "serial:///dev/ttyTHS0:921600"


async def main():
    drone = System()
    print(f"connecting to {URL} ...")
    await drone.connect(system_address=URL)

    async for state in drone.core.connection_state():
        if state.is_connected:
            print("CONNECTED to the Pixhawk")
            break

    try:
        info = await asyncio.wait_for(drone.info.get_version(), 5)
        print(f"PX4 firmware: {info.flight_sw_major}.{info.flight_sw_minor}.{info.flight_sw_patch}")
    except Exception as e:                      # noqa: BLE001
        print("firmware version: n/a", e)

    async def first(gen, timeout=5):
        async for x in gen:
            return x
    for name, gen in [("flight mode", drone.telemetry.flight_mode()),
                      ("health", drone.telemetry.health()),
                      ("position (NED)", drone.telemetry.position_velocity_ned()),
                      ("battery", drone.telemetry.battery()),
                      ("armed", drone.telemetry.armed())]:
        try:
            print(f"{name}: {await asyncio.wait_for(first(gen), 5)}")
        except asyncio.TimeoutError:
            print(f"{name}: no data in 5 s")


if __name__ == "__main__":
    asyncio.run(main())
