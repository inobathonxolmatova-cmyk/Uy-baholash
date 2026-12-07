import React from 'react';
import { FEATURE_SPECS, TrainedLinearModel, formatUsd } from '../ml/linearRegression';

interface TheorySectionProps {
  model: TrainedLinearModel;
}

export const TheorySection: React.FC<TheorySectionProps> = ({ model }) => {
  const b0 = model.weights[0] ?? 0;
  const bArea = model.weights[1] ?? 0;
  const bRooms = model.weights[2] ?? 0;
  const bFurnished = model.weights[3] ?? 0;
  const bMarkaz = model.weights[4] ?? 0;
  const bMetro = model.weights[8] ?? 0;
  const bYevro = model.weights[12] ?? 0;

  return (
    <div className="space-y-8">
      <div className="border-b border-slate-200 pb-5">
        <h1 className="font-display text-2xl sm:text-3xl font-semibold tracking-tight text-slate-900">
          Chiziqli regressiya modeli: nazariya va matematika
        </h1>
        <p className="mt-1 text-sm text-slate-600">
          Sun'iy intellekt fani doirasida ko'p o'lchovli chiziqli regressiya (Multiple Linear Regression) qanday ishlashi va narxni hisoblash algoritmi.
        </p>
      </div>

      {/* Live Equation Banner */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 space-y-4">
        <h2 className="font-display text-base font-semibold text-slate-900">
          01. Joriy o'qitilgan modelning chiziqli tenglamasi
        </h2>
        <p className="text-sm text-slate-600 leading-relaxed">
          Ko'p o'lchovli chiziqli regressiyada uy narxi (<em>ŷ</em>) kiruvchi mustaqil o'zgaruvchilarning (<em>x₁, x₂, …, x₁₅</em>) chiziqli kombinatsiyasi sifatida ifodalanadi. Quyidagi tenglama hozirgi <strong>{model.sampleCount} ta uy</strong> ma'lumoti asosida avtomatik hisoblangan haqiqiy koeffitsientlarni ko'rsatadi:
        </p>

        <div className="rounded-lg border border-slate-200 bg-slate-900 px-5 py-4 font-mono text-xs sm:text-sm text-slate-100 overflow-x-auto leading-relaxed">
          <div>
            <span className="text-sky-400">Narx (ŷ)</span> ={' '}
            <span className="text-amber-300">{Math.round(b0).toLocaleString('en-US')}</span>{' '}
            + <span className="text-emerald-400">{Math.round(bArea)}</span>·(Maydon)
            + <span className="text-emerald-400">{Math.round(bRooms)}</span>·(Xonalar)
            + <span className="text-sky-300">{Math.round(bFurnished)}</span>·(Jihozli)
            + <span className="text-emerald-400">{Math.round(bMarkaz)}</span>·(Markaz)
            + <span className="text-emerald-400">{Math.round(bMetro)}</span>·(Metro_yaqini)
            + <span className="text-emerald-400">{Math.round(bYevro)}</span>·(Yevro_tamir) + …
          </div>
        </div>
      </section>

      {/* Two-column Academic Breakdown */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
        <section className="rounded-xl border border-slate-200 bg-white p-6 space-y-4">
          <h2 className="font-display text-base font-semibold text-slate-900">
            02. Eng kichik kvadratlar usuli (OLS / Normal tenglama)
          </h2>
          <p className="text-sm text-slate-600 leading-relaxed">
            Model barcha o'quv ma'lumotlaridagi haqiqiy narx (<em>yᵢ</em>) va bashorat qilingan narx (<em>ŷᵢ</em>) o'rtasidagi kvadratik xatolar yig'indisini minimallashtiradigan optimal <strong>β</strong> vektorini topadi:
          </p>

          <div className="rounded-lg border border-slate-200 bg-slate-50 px-4 py-3 font-mono text-xs text-slate-800 space-y-2">
            <div>Maqsad funksiyasi: min Σ (yᵢ − ŷᵢ)²</div>
            <div>Normal tenglama: β = (Xᵀ · X + λI)⁻¹ · Xᵀ · y</div>
          </div>

          <p className="text-sm text-slate-600 leading-relaxed">
            Ushbu ilovada matritsalar ko'paytmasi va Gauss–Jordan usuli yordamida tenglamalar tizimi bevosita brauzerda yechiladi. Shu sababli «Ma'lumotlar bazasi» bo'limida yangi uy qo'shganingizda barcha koeffitsientlar bir zumda qayta hisoblanadi.
          </p>
        </section>

        <section className="rounded-xl border border-slate-200 bg-white p-6 space-y-4">
          <h2 className="font-display text-base font-semibold text-slate-900">
            03. Sifat ko'rsatkichlari (Baholash metrikalari)
          </h2>

          <div className="divide-y divide-slate-100 text-sm">
            <div className="py-3 flex items-start justify-between gap-4">
              <div>
                <div className="font-medium text-slate-900">Determinatsiya koeffitsienti (R²)</div>
                <p className="text-xs text-slate-500 mt-0.5">
                  Narx o'zgarishining necha foizi model tanlagan omillar bilan tushuntirilishini ko'rsatadi (100% ga yaqinlashgani yaxshi).
                </p>
              </div>
              <span className="font-mono font-semibold text-sky-700 tabular-nums shrink-0">
                {(model.r2 * 100).toFixed(2)}%
              </span>
            </div>

            <div className="py-3 flex items-start justify-between gap-4">
              <div>
                <div className="font-medium text-slate-900">O'rtacha mutlaq xatolik (MAE)</div>
                <p className="text-xs text-slate-500 mt-0.5">
                  Model bashorati haqiqiy bozor narxidan o'rtacha qancha dollarga farq qilishini bildiradi.
                </p>
              </div>
              <span className="font-mono font-semibold text-slate-900 tabular-nums shrink-0">
                {formatUsd(model.mae)}
              </span>
            </div>

            <div className="py-3 flex items-start justify-between gap-4">
              <div>
                <div className="font-medium text-slate-900">O'rtacha kvadratik xato ildizi (RMSE)</div>
                <p className="text-xs text-slate-500 mt-0.5">
                  Katta xatoliklarga sezgir ko'rsatkich; bashoratning ishonchlilik oralig'ini belgilashda ishlatiladi.
                </p>
              </div>
              <span className="font-mono font-semibold text-slate-900 tabular-nums shrink-0">
                {formatUsd(model.rmse)}
              </span>
            </div>
          </div>
        </section>
      </div>

      {/* Full Feature Dictionary */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 space-y-4">
        <h2 className="font-display text-base font-semibold text-slate-900">
          04. Modeldagi barcha 15 ta xususiyat va kodlash usuli (One-Hot Encoding)
        </h2>
        <p className="text-sm text-slate-600">
          Matematik model matn ko'rinishidagi joylashuv va ta'mir turlarini tushunishi uchun ular 0 va 1 qiymatli indikator o'zgaruvchilarga (dummy variables) o'giriladi.
        </p>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-3 font-medium">Indeks</th>
                <th className="py-2 px-3 font-medium">Xususiyat nomi</th>
                <th className="py-2 px-3 font-medium">Guruh</th>
                <th className="py-2 px-3 font-medium">Izoh</th>
                <th className="py-2 pl-3 text-right font-medium">Joriy vazni (βᵢ)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {FEATURE_SPECS.map((spec, idx) => (
                <tr key={spec.key} className="hover:bg-slate-50/70">
                  <td className="py-2.5 pr-3 font-mono text-slate-500 tabular-nums">β{idx}</td>
                  <td className="py-2.5 px-3 font-medium text-slate-900">{spec.label}</td>
                  <td className="py-2.5 px-3 text-slate-600">{spec.group}</td>
                  <td className="py-2.5 px-3 text-slate-500">{spec.unitLabel}</td>
                  <td className="py-2.5 pl-3 text-right font-mono font-semibold text-slate-900 tabular-nums">
                    {(model.weights[idx] ?? 0) >= 0 ? '+' : ''}
                    {formatUsd(model.weights[idx] ?? 0)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
