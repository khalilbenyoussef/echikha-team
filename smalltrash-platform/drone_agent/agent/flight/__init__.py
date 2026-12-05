from .base import FlightController, VehicleState  # noqa: F401


def make_flight(cfg):
    if cfg.flight == "mavsdk":
        from .mavsdk_flight import MavsdkFlight

        return MavsdkFlight(cfg.mavsdk_address)
    if cfg.flight == "rig":
        from .rig import RigFlight

        return RigFlight(cfg.serial_port, cfg.serial_baud, arrive_radius_m=cfg.arrive_radius_m,
                         camera_height_m=cfg.camera_height_m, cells=cfg.battery_cells,
                         mock_follow=cfg.rig_mock_follow, walk_speed_ms=cfg.rig_walk_speed,
                         home_lat=cfg.home_lat, home_lon=cfg.home_lon)
    from .sim import SimFlight

    return SimFlight(cfg.home_lat, cfg.home_lon, battery_start=cfg.sim_battery_start)
