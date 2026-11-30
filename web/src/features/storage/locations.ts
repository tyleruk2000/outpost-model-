import { queryOptions } from "@tanstack/react-query";
import { api } from "../../api/client";

export interface LocationMeasurement {
  measured_at: string;
  bytes: number;
  read_mb_s: number;
  write_mb_s: number;
  random_read_ms: number;
  random_bytes: number;
  random_reads: number;
}

export interface LocationInfo {
  id: string;
  name: string;
  path: string;
  connected: boolean;
  free_bytes: number | null;
  total_bytes: number | null;
  benchmark: LocationMeasurement | null;
  measuring: boolean;
  error: string | null;
}

export const locationsQuery = queryOptions({
  queryKey: ["storage", "locations"],
  queryFn: ({ signal }) => api.get<{ locations: LocationInfo[] }>("/api/storage/locations", { signal }),
  refetchInterval: ({ state }) => state.data?.locations.some((location) => location.measuring) ? 1000 : false,
});
