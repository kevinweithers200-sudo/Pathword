import { create } from "zustand";

/** The feed filter selection (§11 feed). Empty values mean "no filter". */
export interface FeedFilters {
  docTypes: string[];
  competitorId: string | null;
  topicId: string | null;
  from: string | null; // YYYY-MM-DD
  to: string | null; // YYYY-MM-DD
}

interface FilterState extends FeedFilters {
  toggleDocType: (value: string) => void;
  setCompetitorId: (value: string | null) => void;
  setTopicId: (value: string | null) => void;
  setFrom: (value: string | null) => void;
  setTo: (value: string | null) => void;
  reset: () => void;
}

const EMPTY: FeedFilters = {
  docTypes: [],
  competitorId: null,
  topicId: null,
  from: null,
  to: null,
};

/**
 * Feed filter store (§11). Session-scoped (persists across client navigation),
 * so returning to /feed restores the analyst's last filter selection. The store
 * holds only the selection; the query key derives from it in `useDocumentsFeed`.
 */
export const useFiltersStore = create<FilterState>((set) => ({
  ...EMPTY,
  toggleDocType: (value) =>
    set((state) => ({
      docTypes: state.docTypes.includes(value)
        ? state.docTypes.filter((d) => d !== value)
        : [...state.docTypes, value],
    })),
  setCompetitorId: (competitorId) => set({ competitorId }),
  setTopicId: (topicId) => set({ topicId }),
  setFrom: (from) => set({ from }),
  setTo: (to) => set({ to }),
  reset: () => set({ ...EMPTY }),
}));

/** Stable selector for just the filter values (excludes the setters). */
export function selectFeedFilters(state: FilterState): FeedFilters {
  return {
    docTypes: state.docTypes,
    competitorId: state.competitorId,
    topicId: state.topicId,
    from: state.from,
    to: state.to,
  };
}
