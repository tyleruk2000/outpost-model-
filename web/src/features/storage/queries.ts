import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../../api/client";
import { useLiveEvents } from "../../api/events";
import type { StorageInfo } from "../../api/types";

export const storageKey = ["storage"] as const;

/** The snapshot includes transfers already running when the page opened. */
export function useStorage() {
  const client = useQueryClient();
  const query = useQuery({
    queryKey: storageKey,
    queryFn: ({ signal }) => api.get<StorageInfo>("/api/storage", { signal }),
    refetchInterval: ({ state }) => state.data?.transfers.some((item) => item.status === "running") ? 5000 : false,
  });
  const refresh = () => void client.invalidateQueries({ queryKey: storageKey });
  useLiveEvents((event) => {
    if (event.type !== "storage.progress") return;
    if (event.status !== "running") {
      refresh();
      return;
    }
    client.setQueryData<StorageInfo>(storageKey, (data) => data && ({
      ...data, transfers: [...data.transfers.filter((reading) => reading.run_id !== event.run_id), event],
    }));
  }, { onResync: refresh });
  return query;
}
