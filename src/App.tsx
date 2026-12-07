import { useEffect, useMemo, useState } from 'react';
import {
  DEFAULT_HOUSING_DATASET,
  HouseInput,
  HouseRecord,
  QUICK_PRESETS,
} from './data/housingDataset';
import { trainLinearRegressionModel } from './ml/linearRegression';
import { PredictionWorkspace } from './components/PredictionWorkspace';
import { RegressionCharts } from './components/RegressionCharts';
import { DatasetManager } from './components/DatasetManager';
import { TheorySection } from './components/TheorySection';

type ActiveTab = 'predict' | 'charts' | 'dataset' | 'theory';

const STORAGE_KEY = 'uybaho_dataset_v1';

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('predict');
  const [usdRate, setUsdRate] = useState<number>(12850);

  const [dataset, setDataset] = useState<HouseRecord[]>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        if (Array.isArray(parsed) && parsed.length >= 20) {
          return parsed;
        }
      }
    } catch {
      // Ignore storage errors
    }
    return DEFAULT_HOUSING_DATASET;
  });

  const [houseInput, setHouseInput] = useState<Omit<HouseInput, 'furnished'>>(() => ({
    ...QUICK_PRESETS[0].input,
  }));

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(dataset));
    } catch {
      // Ignore storage errors
    }
  }, [dataset]);

  const trainedModel = useMemo(() => trainLinearRegressionModel(dataset), [dataset]);

  const handleAddRecord = (record: HouseRecord) => {
    setDataset((prev) => [record, ...prev]);
  };

  const handleDeleteRecord = (id: string) => {
    setDataset((prev) => (prev.length > 20 ? prev.filter((item) => item.id !== id) : prev));
  };

  const handleResetDataset = () => {
    setDataset(DEFAULT_HOUSING_DATASET);
  };

  const navItems: { id: ActiveTab; label: string }[] = [
    { id: 'predict', label: 'Bashorat' },
    { id: 'charts', label: 'Regressiya grafigi' },
    { id: 'dataset', label: "Ma'lumotlar bazasi" },
    { id: 'theory', label: 'Nazariya va formula' },
  ];

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* Strict 3-Zone Top Bar Contract */}
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur-xs">
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-8 px-4 sm:px-6 lg:px-8 h-16">
          {/* Zone 1: Single text wordmark */}
          <button
            type="button"
            onClick={() => setActiveTab('predict')}
            className="font-display text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0 cursor-pointer"
          >
            UyBaho
          </button>

          {/* Zone 2: 4 concise single-line nav links */}
          <nav className="hidden md:flex items-center gap-7 text-sm font-medium text-slate-600">
            {navItems.map((item) => {
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`relative py-1 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    isActive
                      ? 'text-slate-900 font-semibold'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {item.label}
                  {isActive && (
                    <span className="absolute inset-x-0 -bottom-[21px] h-0.5 bg-sky-600" />
                  )}
                </button>
              );
            })}
          </nav>

          {/* Zone 3: 1 primary CTA */}
          <div className="flex items-center shrink-0">
            <button
              type="button"
              onClick={() => setActiveTab('dataset')}
              className="rounded-lg bg-slate-900 px-4 py-2 text-xs font-medium text-white hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              O'quv bazasini tahrirlash
            </button>
          </div>
        </div>

        {/* Compact Mobile Nav Strip */}
        <div className="flex md:hidden items-center gap-2 overflow-x-auto border-t border-slate-100 px-4 py-2">
          {navItems.map((item) => {
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`rounded-md px-3 py-1.5 text-xs font-medium whitespace-nowrap shrink-0 ${
                  isActive
                    ? 'bg-sky-600 text-white'
                    : 'bg-slate-100 text-slate-700'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto w-full max-w-7xl flex-1 px-4 sm:px-6 lg:px-8 py-8">
        {activeTab === 'predict' && (
          <PredictionWorkspace
            model={trainedModel}
            input={houseInput}
            onChangeInput={setHouseInput}
            usdRate={usdRate}
            onChangeUsdRate={setUsdRate}
            onOpenCharts={() => setActiveTab('charts')}
          />
        )}

        {activeTab === 'charts' && (
          <RegressionCharts
            dataset={dataset}
            model={trainedModel}
            currentInput={houseInput}
          />
        )}

        {activeTab === 'dataset' && (
          <DatasetManager
            dataset={dataset}
            model={trainedModel}
            onAddRecord={handleAddRecord}
            onDeleteRecord={handleDeleteRecord}
            onResetDataset={handleResetDataset}
          />
        )}

        {activeTab === 'theory' && <TheorySection model={trainedModel} />}
      </main>

      {/* Clean Quiet Footer */}
      <footer className="border-t border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl flex-col sm:flex-row items-center justify-between gap-3 px-4 sm:px-6 lg:px-8 py-5 text-xs text-slate-500">
          <span>
            Chiziqli regressiya modelini amalda qo'llash — Uy narxlari bashorati
          </span>
          <span className="tabular-nums">
            {trainedModel.sampleCount} ta namuna · R² = {(trainedModel.r2 * 100).toFixed(1)}% · OLS Normal tenglama
          </span>
        </div>
      </footer>
    </div>
  );
}
