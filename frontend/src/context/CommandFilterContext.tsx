import React, { createContext, useContext, useState } from 'react';

export type DateRangePreset = 'ALL' | '24H' | '7D' | '30D';

interface CommandFilterContextValue {
  dateRange: DateRangePreset;
  setDateRange: (range: DateRangePreset) => void;
  getDateBounds: () => { startDateIso?: string; endDateIso?: string };
}

const CommandFilterContext = createContext<CommandFilterContextValue>({
  dateRange: 'ALL',
  setDateRange: () => {},
  getDateBounds: () => ({}),
});

export const CommandFilterProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [dateRange, setDateRange] = useState<DateRangePreset>('ALL');

  const getDateBounds = () => {
    if (dateRange === 'ALL') return {};
    const now = new Date();
    const hours = dateRange === '24H' ? 24 : dateRange === '7D' ? 24 * 7 : 24 * 30;
    const start = new Date(now.getTime() - hours * 3600 * 1000);
    return {
      startDateIso: start.toISOString(),
      endDateIso: now.toISOString(),
    };
  };

  return (
    <CommandFilterContext.Provider value={{ dateRange, setDateRange, getDateBounds }}>
      {children}
    </CommandFilterContext.Provider>
  );
};

export const useCommandFilter = () => useContext(CommandFilterContext);
