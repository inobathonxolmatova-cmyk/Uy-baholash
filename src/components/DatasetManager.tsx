import React, { useMemo, useState } from 'react';
import { Download, Plus, RotateCcw, Search, Trash2, X } from 'lucide-react';
import {
  AGE_OPTIONS,
  BuildingAge,
  CONDITION_OPTIONS,
  ConditionLevel,
  HouseRecord,
  LOCATION_OPTIONS,
  LocationTier,
  PROPERTY_TYPE_OPTIONS,
  PROXIMITY_OPTIONS,
  PropertyType,
  ProximityLevel,
} from '../data/housingDataset';
import { TrainedLinearModel, formatUsd } from '../ml/linearRegression';

interface DatasetManagerProps {
  dataset: HouseRecord[];
  model: TrainedLinearModel;
  onAddRecord: (record: HouseRecord) => void;
  onDeleteRecord: (id: string) => void;
  onResetDataset: () => void;
}

export const DatasetManager: React.FC<DatasetManagerProps> = ({
  dataset,
  model,
  onAddRecord,
  onDeleteRecord,
  onResetDataset,
}) => {
  const [searchQuery, setSearchQuery] = useState('');
  const [furnishedFilter, setFurnishedFilter] = useState<'all' | 'furnished' | 'unfurnished'>('all');
  const [locationFilter, setLocationFilter] = useState<'all' | LocationTier>('all');
  const [showAddForm, setShowAddForm] = useState(false);

  // Add form state
  const [title, setTitle] = useState('');
  const [districtLabel, setDistrictLabel] = useState('');
  const [locationTier, setLocationTier] = useState<LocationTier>('orta_tuman');
  const [proximity, setProximity] = useState<ProximityLevel>('metro_markaz');
  const [propertyType, setPropertyType] = useState<PropertyType>('kvartira_yangi');
  const [area, setArea] = useState(70);
  const [rooms, setRooms] = useState(2);
  const [floor, setFloor] = useState(4);
  const [totalFloors, setTotalFloors] = useState(9);
  const [condition, setCondition] = useState<ConditionLevel>('yevro');
  const [buildingAge, setBuildingAge] = useState<BuildingAge>('yangi');
  const [furnished, setFurnished] = useState(true);
  const [priceUsd, setPriceUsd] = useState(88000);
  const [formError, setFormError] = useState('');

  const predictionMap = useMemo(() => {
    const map = new Map<string, { predicted: number; residual: number }>();
    model.predictions.forEach((p) => map.set(p.id, { predicted: p.predicted, residual: p.residual }));
    return map;
  }, [model.predictions]);

  const filteredRecords = useMemo(() => {
    return dataset.filter((item) => {
      if (furnishedFilter === 'furnished' && !item.furnished) return false;
      if (furnishedFilter === 'unfurnished' && item.furnished) return false;
      if (locationFilter !== 'all' && item.locationTier !== locationFilter) return false;

      if (searchQuery.trim()) {
        const q = searchQuery.toLowerCase();
        const matchTitle = item.title.toLowerCase().includes(q);
        const matchDistrict = item.districtLabel.toLowerCase().includes(q);
        if (!matchTitle && !matchDistrict) return false;
      }
      return true;
    });
  }, [dataset, furnishedFilter, locationFilter, searchQuery]);

  const handleAddSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!title.trim() || !districtLabel.trim()) {
      setFormError("Iltimos, uy nomi va tuman/manzilini kiriting.");
      return;
    }
    if (priceUsd < 5000 || area < 15) {
      setFormError("Maydon kamida 15 m² va narx kamida $5,000 bo'lishi kerak.");
      return;
    }

    const newRecord: HouseRecord = {
      id: `uy-${Date.now()}`,
      title: title.trim(),
      districtLabel: districtLabel.trim(),
      locationTier,
      proximity,
      propertyType,
      area,
      rooms,
      floor,
      totalFloors,
      condition,
      buildingAge,
      furnished,
      priceUsd,
    };

    onAddRecord(newRecord);
    setTitle('');
    setDistrictLabel('');
    setFormError('');
    setShowAddForm(false);
  };

  const handleExportCsv = () => {
    const headers = [
      'ID',
      'Nomi',
      'Manzil',
      'Hudud',
      'Joylashuv_qulayligi',
      'Uy_turi',
      'Maydon_m2',
      'Xonalar',
      'Qavat',
      'Jami_qavatlar',
      'Tamir',
      'Bino_yoshi',
      'Jihozli',
      'Haqiqiy_narx_USD',
      'Model_bashorati_USD',
    ];

    const rows = dataset.map((r) => {
      const pred = predictionMap.get(r.id)?.predicted ?? 0;
      return [
        r.id,
        `"${r.title.replace(/"/g, '""')}"`,
        `"${r.districtLabel.replace(/"/g, '""')}"`,
        r.locationTier,
        r.proximity,
        r.propertyType,
        r.area,
        r.rooms,
        r.floor,
        r.totalFloors,
        r.condition,
        r.buildingAge,
        r.furnished ? 'Ha' : "Yo'q",
        r.priceUsd,
        Math.round(pred),
      ].join(',');
    });

    const csvContent = [headers.join(','), ...rows].join('\n');
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'uy_narxlari_dataset.csv';
    link.click();
    URL.revokeObjectURL(url);
  };

  const canDelete = dataset.length > 20;

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-4 border-b border-slate-200 pb-5">
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-semibold tracking-tight text-slate-900">
            O'quv ma'lumotlar bazasi ({dataset.length} ta uy)
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Yangi uy ma'lumotini qo'shsangiz, chiziqli regressiya modeli darhol qayta o'qitiladi va barcha koeffitsientlar yangilanadi.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={handleExportCsv}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 transition-colors whitespace-nowrap"
          >
            <Download className="h-3.5 w-3.5" />
            CSV yuklab olish
          </button>
          <button
            type="button"
            onClick={onResetDataset}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 transition-colors whitespace-nowrap"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Bazani tiklash
          </button>
          <button
            type="button"
            onClick={() => setShowAddForm((prev) => !prev)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-4 py-2 text-xs font-medium text-white hover:bg-sky-700 transition-colors whitespace-nowrap"
          >
            {showAddForm ? <X className="h-3.5 w-3.5" /> : <Plus className="h-3.5 w-3.5" />}
            {showAddForm ? 'Yopish' : "Yangi uy qo'shish"}
          </button>
        </div>
      </div>

      {/* Add New Observation Form */}
      {showAddForm && (
        <form
          onSubmit={handleAddSubmit}
          className="rounded-xl border border-sky-200 bg-sky-50/40 p-6 space-y-4"
        >
          <div className="flex items-center justify-between">
            <h2 className="font-display text-base font-semibold text-slate-900">
              O'quv to'plamiga yangi uy qo'shish
            </h2>
            <span className="text-xs text-slate-500">Model avtomatik qayta hisoblanadi</span>
          </div>

          {formError && (
            <div className="rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-2 text-xs font-medium text-rose-700">
              {formError}
            </div>
          )}

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="sm:col-span-2">
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Uy tavsifi / nomi
              </label>
              <input
                type="text"
                placeholder="Masalan: Chilonzorda 3 xonali yangi kvartira"
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 focus:border-sky-600 focus:outline-none"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Tuman / Manzil
              </label>
              <input
                type="text"
                placeholder="Masalan: Chilonzor, 7-mavze"
                value={districtLabel}
                onChange={(e) => setDistrictLabel(e.target.value)}
                className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 focus:border-sky-600 focus:outline-none"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Haqiqiy sotuv narxi (USD)
              </label>
              <input
                type="number"
                min={5000}
                max={900000}
                step={500}
                value={priceUsd}
                onChange={(e) => setPriceUsd(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 font-mono text-sm text-slate-900 tabular-nums focus:border-sky-600 focus:outline-none"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">Hudud toifasi</label>
              <select
                value={locationTier}
                onChange={(e) => setLocationTier(e.target.value as LocationTier)}
                className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 focus:border-sky-600 focus:outline-none"
              >
                {LOCATION_OPTIONS.map((o) => (
                  <option key={o.value} value={o.value}>
                    {o.label}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Joylashuv qulayligi
              </label>
              <select
                value={proximity}
                onChange={(e) => setProximity(e.target.value as ProximityLevel)}
                className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 focus:border-sky-600 focus:outline-none"
              >
                {PROXIMITY_OPTIONS.map((o) => (
                  <option key={o.value} value={o.value}>
                    {o.label}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">Uy turi</label>
              <select
                value={propertyType}
                onChange={(e) => setPropertyType(e.target.value as PropertyType)}
                className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 focus:border-sky-600 focus:outline-none"
              >
                {PROPERTY_TYPE_OPTIONS.map((o) => (
                  <option key={o.value} value={o.value}>
                    {o.label}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">Ta'mir holati</label>
              <select
                value={condition}
                onChange={(e) => setCondition(e.target.value as ConditionLevel)}
                className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 focus:border-sky-600 focus:outline-none"
              >
                {CONDITION_OPTIONS.map((o) => (
                  <option key={o.value} value={o.value}>
                    {o.label}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">Maydon (m²)</label>
              <input
                type="number"
                min={20}
                max={400}
                value={area}
                onChange={(e) => setArea(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 font-mono text-sm text-slate-900 tabular-nums focus:border-sky-600 focus:outline-none"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">Xonalar soni</label>
              <input
                type="number"
                min={1}
                max={10}
                value={rooms}
                onChange={(e) => setRooms(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 font-mono text-sm text-slate-900 tabular-nums focus:border-sky-600 focus:outline-none"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Qavat / Jami qavat
              </label>
              <div className="flex items-center gap-2">
                <input
                  type="number"
                  min={1}
                  max={25}
                  value={floor}
                  onChange={(e) => setFloor(Number(e.target.value))}
                  className="w-1/2 rounded-lg border border-slate-200 bg-white px-2.5 py-2 font-mono text-sm text-slate-900 tabular-nums"
                />
                <span className="text-slate-400">/</span>
                <input
                  type="number"
                  min={1}
                  max={25}
                  value={totalFloors}
                  onChange={(e) => setTotalFloors(Number(e.target.value))}
                  className="w-1/2 rounded-lg border border-slate-200 bg-white px-2.5 py-2 font-mono text-sm text-slate-900 tabular-nums"
                />
              </div>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">Bino yoshi</label>
              <select
                value={buildingAge}
                onChange={(e) => setBuildingAge(e.target.value as BuildingAge)}
                className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 focus:border-sky-600 focus:outline-none"
              >
                {AGE_OPTIONS.map((o) => (
                  <option key={o.value} value={o.value}>
                    {o.label}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-4 pt-2 border-t border-sky-200/70">
            <div className="flex items-center gap-3">
              <span className="text-xs font-medium text-slate-700">Jihozlanishi:</span>
              <div className="flex items-center gap-1 rounded-lg bg-white border border-slate-200 p-1">
                <button
                  type="button"
                  onClick={() => setFurnished(true)}
                  className={`rounded-md px-3 py-1 text-xs font-medium transition-colors ${
                    furnished ? 'bg-sky-600 text-white' : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Jihoz bilan
                </button>
                <button
                  type="button"
                  onClick={() => setFurnished(false)}
                  className={`rounded-md px-3 py-1 text-xs font-medium transition-colors ${
                    !furnished ? 'bg-slate-800 text-white' : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Jihozsiz
                </button>
              </div>
            </div>

            <button
              type="submit"
              className="rounded-lg bg-slate-900 px-5 py-2 text-xs font-medium text-white hover:bg-slate-800 transition-colors"
            >
              Qo'shish va modelni qayta o'qitish
            </button>
          </div>
        </form>
      )}

      {/* Search & Filters */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
        <div className="relative flex-1 max-w-sm">
          <Search className="h-4 w-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            placeholder="Tuman yoki uy nomi bo'yicha qidirish..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            className="w-full rounded-lg border border-slate-200 bg-white pl-9 pr-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-sky-600 focus:outline-none"
          />
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1 rounded-lg bg-slate-100 p-1">
            <button
              type="button"
              onClick={() => setFurnishedFilter('all')}
              className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                furnishedFilter === 'all'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Barchasi
            </button>
            <button
              type="button"
              onClick={() => setFurnishedFilter('furnished')}
              className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                furnishedFilter === 'furnished'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Jihoz bilan
            </button>
            <button
              type="button"
              onClick={() => setFurnishedFilter('unfurnished')}
              className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                furnishedFilter === 'unfurnished'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Jihozsiz
            </button>
          </div>

          <select
            value={locationFilter}
            onChange={(e) => setLocationFilter(e.target.value as 'all' | LocationTier)}
            className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 focus:border-sky-600 focus:outline-none"
          >
            <option value="all">Barcha hududlar</option>
            {LOCATION_OPTIONS.map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Data Table */}
      <div className="rounded-xl border border-slate-200 bg-white overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-500">
                <th className="py-3 px-4 font-medium">Uy va manzil</th>
                <th className="py-3 px-3 font-medium">Hudud toifasi</th>
                <th className="py-3 px-3 font-medium">Parametrlar</th>
                <th className="py-3 px-3 font-medium">Jihozlanishi</th>
                <th className="py-3 px-3 text-right font-medium">Haqiqiy narx</th>
                <th className="py-3 px-3 text-right font-medium">Model bashorati</th>
                <th className="py-3 px-3 text-right font-medium">Xatolik (Δ)</th>
                <th className="py-3 px-3 text-right font-medium">Amal</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {filteredRecords.length === 0 ? (
                <tr>
                  <td colSpan={8} className="py-10 text-center text-sm text-slate-500">
                    Qidiruv shartlariga mos uy topilmadi.
                  </td>
                </tr>
              ) : (
                filteredRecords.map((rec) => {
                  const predObj = predictionMap.get(rec.id);
                  const locLabel = LOCATION_OPTIONS.find(
                    (l) => l.value === rec.locationTier
                  )?.shortLabel;
                  const typeLabel = PROPERTY_TYPE_OPTIONS.find(
                    (t) => t.value === rec.propertyType
                  )?.shortLabel;
                  const condLabel =
                    rec.condition === 'yevro'
                      ? 'Yevro'
                      : rec.condition === 'orta'
                        ? "O'rta"
                        : "Ta'mirsiz";

                  return (
                    <tr key={rec.id} className="hover:bg-slate-50/70">
                      <td className="py-3 px-4">
                        <div className="font-medium text-slate-900">{rec.title}</div>
                        <div className="text-slate-500 mt-0.5">{rec.districtLabel}</div>
                      </td>
                      <td className="py-3 px-3 text-slate-700">{locLabel}</td>
                      <td className="py-3 px-3 text-slate-600 tabular-nums">
                        {rec.area} m² · {rec.rooms} xona · {typeLabel} · {condLabel}
                      </td>
                      <td className="py-3 px-3">
                        <span
                          className={`font-medium ${
                            rec.furnished ? 'text-sky-700' : 'text-slate-600'
                          }`}
                        >
                          {rec.furnished ? 'Jihoz bilan' : 'Jihozsiz'}
                        </span>
                      </td>
                      <td className="py-3 px-3 text-right font-mono font-semibold text-slate-900 tabular-nums">
                        {formatUsd(rec.priceUsd)}
                      </td>
                      <td className="py-3 px-3 text-right font-mono text-slate-700 tabular-nums">
                        {predObj ? formatUsd(predObj.predicted) : '—'}
                      </td>
                      <td
                        className={`py-3 px-3 text-right font-mono tabular-nums ${
                          predObj && Math.abs(predObj.residual) > model.rmse * 1.3
                            ? 'text-amber-700'
                            : 'text-slate-500'
                        }`}
                      >
                        {predObj
                          ? `${predObj.residual >= 0 ? '+' : ''}${formatUsd(predObj.residual)}`
                          : '—'}
                      </td>
                      <td className="py-3 px-3 text-right">
                        <button
                          type="button"
                          disabled={!canDelete}
                          onClick={() => onDeleteRecord(rec.id)}
                          title={
                            canDelete
                              ? "Ushbu qatorni o'chirish"
                              : "Model barqarorligi uchun kamida 20 ta namuna kerak"
                          }
                          className="inline-flex items-center justify-center rounded-md p-1.5 text-slate-400 hover:text-rose-600 hover:bg-rose-50 disabled:opacity-30 disabled:pointer-events-none transition-colors"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
