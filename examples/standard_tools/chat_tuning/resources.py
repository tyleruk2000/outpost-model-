from dataclasses import dataclass
@dataclass(frozen=True)
class DeviceLimit:
    rss_bytes:int=8*2**30
    driver_bytes:int=12*2**30
    sample_seconds:float=.125
    def stop_reason(self,rss,driver):
        if rss>self.rss_bytes:return 'child_rss_limit'
        if driver>self.driver_bytes:return 'child_mps_driver_limit'
