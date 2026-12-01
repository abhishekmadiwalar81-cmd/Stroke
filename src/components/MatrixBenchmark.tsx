import { useMemo, useState } from 'react';
import { Search, ArrowUpRight } from 'lucide-react';
import { ALL_TOOLKITS, TECHNIQUE_TAXONOMY, TechniqueId } from '../data/taxonomy';
import {
  CohortRecord,
  PatientProfile,
  PreprocessingConfig,
  STROKE_CLASSES,
  StrokeClass,
  runTestFramework,
} from '../engine/strokeMiningEngine';

interface MatrixBenchmarkProps {
  cohort: CohortRecord[];
  preprocessingConfig: PreprocessingConfig;
  kFolds: number;
  onChangeKFolds: (k: number) => void;
  onLoadPatient: (patient: PatientProfile) => void;
  onOpenTechnique: (view: 'lab' | 'workflow' | 'benchmark', tech?: TechniqueId) => void;
  onOpenAddPatient?: () => void;
}

const ROC_COLORS = ['#B9382C', '#1E4E8C', '#0F6E6E', '#64748B'];

export function MatrixBenchmark({
  cohort,
  preprocessingConfig,
  kFolds,
  onChangeKFolds,
  onLoadPatient,
  onOpenTechnique,
  onOpenAddPatient,
}: MatrixBenchmarkProps) {
  const [searchQuery, setSearchQuery] = useState('');
  const [classFilter, setClassFilter] = useState<'All' | StrokeClass>('All');

  const testResults = useMemo(
    () => runTestFramework(cohort, kFolds, preprocessingConfig),
    [cohort, kFolds, preprocessingConfig],
  );

  const filteredCohort = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return cohort.filter((rec) => {
      if (classFilter !== 'All' && rec.actualClass !== classFilter) return false;
      if (!q) return true;
      return (
        rec.id.toLowerCase().includes(q) ||
        (rec.name?.toLowerCase().includes(q) ?? false) ||
        rec.actualClass.toLowerCase().includes(q) ||
        rec.smoking.toLowerCase().includes(q)
      );
    });
  }, [cohort, searchQuery, classFilter]);

  return (
    <div className="space-y-12 pb-16">
      {/* Test Framework Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 border-b border-[#DDE3EC] pb-5">
        <div>
          <h1 className="font-serif text-3xl font-semibold text-[#0F172A]">
            Test Framework & Toolkit Coverage Matrix
          </h1>
          <p className="mt-1 text-sm text-[#475569]">
            Stratified K-Fold ROC-AUC evaluation across Dlib & Shogun, Weka & Nieme, Scikit-Learn, and Java Machine Learning, plus full 11×13 technique audit.
          </p>
        </div>

        <div className="flex items-center gap-1 p-1 bg-[#EFF2F6] self-start lg:self-auto">
          {[3, 5, 10].map((k) => (
            <button
              key={k}
              type="button"
              onClick={() => onChangeKFolds(k)}
              className={`px-3.5 py-1.5 text-xs font-mono font-medium cursor-pointer whitespace-nowrap transition-colors ${
                kFolds === k ? 'bg-white text-[#0F172A] shadow-xs' : 'text-[#64748B] hover:text-[#0F172A]'
              }`}
            >
              {k}-Fold CV
            </button>
          ))}
        </div>
      </div>

      {/* ROC Curve & Comparative Test Table */}
      <section className="grid grid-cols-1 xl:grid-cols-12 gap-8 items-stretch">
        <div className="xl:col-span-5 bg-white border border-[#DDE3EC] p-6 flex flex-col justify-between">
          <div>
            <h2 className="text-sm font-semibold text-[#0F172A]">
              Empirical ROC Discrimination Curves ({kFolds}-Fold Stratified)
            </h2>
            <p className="text-xs text-[#64748B] mt-0.5 mb-4">
              True Positive Rate vs. False Positive Rate on 240-patient stroke cohort
            </p>
          </div>

          <svg viewBox="0 0 380 320" className="w-full h-auto bg-[#F9FAFC] border border-[#DDE3EC]">
            {/* Grid */}
            {[0.25, 0.5, 0.75, 1].map((v) => {
              const x = 45 + v * 310;
              const y = 275 - v * 245;
              return (
                <g key={v}>
                  <line x1={x} y1="30" x2={x} y2="275" stroke="#E2E8F0" />
                  <line x1="45" y1={y} x2="355" y2={y} stroke="#E2E8F0" />
                  <text x={x - 10} y="292" fontSize="9.5" fill="#64748B" fontFamily="IBM Plex Mono">
                    {v.toFixed(2)}
                  </text>
                  <text x="12" y={y + 3} fontSize="9.5" fill="#64748B" fontFamily="IBM Plex Mono">
                    {v.toFixed(2)}
                  </text>
                </g>
              );
            })}
            {/* Diagonal Chance Reference */}
            <line x1="45" y1="275" x2="355" y2="30" stroke="#94A3B8" strokeDasharray="4 4" strokeWidth="1.2" />

            {/* ROC Polylines */}
            {testResults.map((fw, idx) => (
              <polyline
                key={fw.toolkitId}
                fill="none"
                stroke={ROC_COLORS[idx]}
                strokeWidth={idx === 0 ? '2.4' : '1.7'}
                points={fw.rocCurve
                  .map((pt) => `${45 + pt.fpr * 310},${275 - pt.tpr * 245}`)
                  .join(' ')}
              />
            ))}

            <text x="148" y="312" fontSize="10" fill="#475569" fontFamily="IBM Plex Mono">
              False Positive Rate (1 - Spec.)
            </text>
            <text x="12" y="18" fontSize="10" fill="#475569" fontFamily="IBM Plex Mono">
              True Positive Rate (Sens.)
            </text>
          </svg>

          <div className="mt-4 flex flex-wrap gap-4 text-xs text-[#475569]">
            {testResults.map((fw, idx) => (
              <span key={fw.toolkitId} className="whitespace-nowrap">
                <strong style={{ color: ROC_COLORS[idx] }}>━</strong> {fw.label}
              </span>
            ))}
          </div>
        </div>

        {/* Benchmark Metrics Table */}
        <div className="xl:col-span-7 bg-white border border-[#DDE3EC] p-6 flex flex-col justify-between">
          <div>
            <h2 className="text-sm font-semibold text-[#0F172A]">
              Validation Suite Summary ({kFolds}-Fold Stratified Cross-Validation)
            </h2>
            <p className="text-xs text-[#64748B] mt-0.5 mb-5">
              Active preprocessing: {preprocessingConfig.scaling.toUpperCase()} · Imputation:{' '}
              {preprocessingConfig.imputation.toUpperCase()} · SMOTE:{' '}
              {preprocessingConfig.smote ? 'Enabled' : 'Disabled'}
            </p>

            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-[#DDE3EC] text-[#64748B]">
                    <th className="py-2.5 text-left font-medium">Test Framework</th>
                    <th className="py-2.5 text-right font-medium">ROC-AUC</th>
                    <th className="py-2.5 text-right font-medium">Accuracy</th>
                    <th className="py-2.5 text-right font-medium">Sensitivity</th>
                    <th className="py-2.5 text-right font-medium">Specificity</th>
                    <th className="py-2.5 text-right font-medium">Brier</th>
                    <th className="py-2.5 text-right font-medium">± Fold SD</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#DDE3EC]">
                  {testResults.map((fw) => (
                    <tr key={fw.toolkitId} className="hover:bg-[#F9FAFC]">
                      <td className="py-3.5 pr-4">
                        <p className="font-semibold text-[#0F172A]">{fw.label}</p>
                        <p className="text-[11px] text-[#64748B]">{fw.frameworkGroup}</p>
                      </td>
                      <td className="py-3.5 text-right font-mono tabular-nums font-semibold text-[#B9382C]">
                        {fw.auc.toFixed(3)}
                      </td>
                      <td className="py-3.5 text-right font-mono tabular-nums text-[#0F172A]">
                        {fw.accuracy.toFixed(1)}%
                      </td>
                      <td className="py-3.5 text-right font-mono tabular-nums text-[#0F172A]">
                        {fw.sensitivity.toFixed(1)}%
                      </td>
                      <td className="py-3.5 text-right font-mono tabular-nums text-[#0F172A]">
                        {fw.specificity.toFixed(1)}%
                      </td>
                      <td className="py-3.5 text-right font-mono tabular-nums text-[#1E4E8C]">
                        {fw.brierScore.toFixed(3)}
                      </td>
                      <td className="py-3.5 text-right font-mono tabular-nums text-[#64748B]">
                        ±{fw.foldStd.toFixed(2)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <p className="mt-6 pt-4 border-t border-[#DDE3EC] text-xs text-[#64748B]">
            Lower Brier scores indicate superior probability calibration for clinical stroke triage thresholds. Toggle SMOTE or scaling in the Preprocessing Lab to inspect sensitivity shifts.
          </p>
        </div>
      </section>

      {/* Complete 11 x 13 Technique-by-Toolkit Cross-Reference Matrix */}
      <section className="bg-white border border-[#DDE3EC] p-6 space-y-4">
        <div>
          <h2 className="font-serif text-2xl font-semibold text-[#0F172A]">
            11 × 13 Technique-to-Toolkit Architecture Matrix
          </h2>
          <p className="text-xs text-[#64748B] mt-1">
            Every checked intersection maps a data mining paradigm to its active framework. Click any technique row to launch its interactive lab module.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs border-collapse">
            <thead>
              <tr className="border-b border-[#DDE3EC] text-[#64748B]">
                <th className="py-3 px-2 text-left font-medium sticky left-0 bg-white">Technique</th>
                {ALL_TOOLKITS.map((tool) => (
                  <th
                    key={tool}
                    className="py-3 px-2 text-center font-medium whitespace-nowrap text-[11px]"
                  >
                    {tool === 'Java Machine Learning' ? 'Java-ML' : tool}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-[#DDE3EC]">
              {TECHNIQUE_TAXONOMY.map((tech) => (
                <tr key={tech.id} className="hover:bg-[#F9FAFC]">
                  <td className="py-2.5 px-2 sticky left-0 bg-white">
                    <button
                      type="button"
                      onClick={() => onOpenTechnique(tech.targetView, tech.id)}
                      className="text-left font-medium text-[#0F172A] hover:text-[#1E4E8C] inline-flex items-center gap-1 cursor-pointer whitespace-nowrap"
                    >
                      <span className="font-mono text-[#64748B]">{tech.index}.</span>
                      <span>{tech.shortTitle}</span>
                      <ArrowUpRight className="w-3 h-3 text-[#64748B]" />
                    </button>
                  </td>
                  {ALL_TOOLKITS.map((tool) => {
                    const supported = tech.tools.includes(tool);
                    return (
                      <td key={tool} className="py-2.5 px-2 text-center font-mono">
                        {supported ? (
                          <span className="inline-block w-5 h-5 leading-5 bg-[#EEF4FB] text-[#1E4E8C] font-semibold">
                            ■
                          </span>
                        ) : (
                          <span className="text-[#CBD5E1]">·</span>
                        )}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Clinical Cohort Explorer Table */}
      <section className="bg-white border border-[#DDE3EC] p-6 space-y-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <h2 className="font-serif text-2xl font-semibold text-[#0F172A]">
              Clinical Cohort Registry
            </h2>
            <p className="text-xs text-[#64748B] mt-0.5">
              Showing {Math.min(18, filteredCohort.length)} of {filteredCohort.length} matching records · Click any patient row to load into the Live Predictor.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            {onOpenAddPatient && (
              <button
                type="button"
                onClick={onOpenAddPatient}
                className="px-3.5 py-1.5 text-xs font-medium text-white bg-[#1E4E8C] hover:bg-[#173D6E] transition-colors cursor-pointer whitespace-nowrap"
              >
                Add Patient
              </button>
            )}
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-[#64748B] absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search ID, name, subtype..."
                className="pl-8 pr-3 py-1.5 text-xs bg-[#F6F7F9] border border-[#DDE3EC] text-[#0F172A] focus:outline-none focus:border-[#1E4E8C]"
              />
            </div>

            <div className="flex items-center gap-1 p-1 bg-[#EFF2F6]">
              {(['All', ...STROKE_CLASSES] as const).map((cls) => (
                <button
                  key={cls}
                  type="button"
                  onClick={() => setClassFilter(cls)}
                  className={`px-2.5 py-1 text-xs font-medium cursor-pointer whitespace-nowrap ${
                    classFilter === cls ? 'bg-white text-[#0F172A] shadow-xs' : 'text-[#64748B]'
                  }`}
                >
                  {cls}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-[#DDE3EC] text-[#64748B]">
                <th className="py-2.5 text-left font-medium">Patient ID</th>
                <th className="py-2.5 text-right font-medium">Age</th>
                <th className="py-2.5 text-right font-medium">Sys. BP</th>
                <th className="py-2.5 text-right font-medium">Glucose</th>
                <th className="py-2.5 text-right font-medium">BMI</th>
                <th className="py-2.5 text-left pl-4 font-medium">Comorbidities</th>
                <th className="py-2.5 text-left font-medium">Actual Subtype</th>
                <th className="py-2.5 text-right font-medium">10-Yr Risk</th>
                <th className="py-2.5 text-right font-medium">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#DDE3EC]">
              {filteredCohort.slice(0, 18).map((rec) => {
                const flags = [
                  rec.hypertension ? 'HTN' : null,
                  rec.heartDisease ? 'HD' : null,
                  rec.atrialFib ? 'AFib' : null,
                  rec.priorTIA ? 'TIA' : null,
                ]
                  .filter(Boolean)
                  .join(' · ');
                return (
                  <tr key={rec.id} className="hover:bg-[#F9FAFC]">
                    <td className="py-2.5 font-mono font-medium text-[#0F172A]">
                      {rec.id}
                      {rec.name && (
                        <span className="ml-2 text-xs font-sans font-normal text-[#475569]">{rec.name}</span>
                      )}
                      {rec.isCustom && (
                        <span className="ml-2 text-[10px] text-[#1E4E8C] font-sans font-medium">Custom</span>
                      )}
                      {rec.isCryptogenicOutlier && (
                        <span className="ml-2 text-[10px] text-[#B9382C] font-sans">Outlier</span>
                      )}
                    </td>
                    <td className="py-2.5 text-right font-mono tabular-nums">{rec.age}</td>
                    <td className="py-2.5 text-right font-mono tabular-nums">{rec.systolicBP}</td>
                    <td className="py-2.5 text-right font-mono tabular-nums">{rec.avgGlucose}</td>
                    <td className="py-2.5 text-right font-mono tabular-nums text-[#475569]">
                      {rec.bmi !== null ? rec.bmi.toFixed(1) : 'Missing'}
                    </td>
                    <td className="py-2.5 pl-4 text-[#475569]">{flags || 'None'}</td>
                    <td className="py-2.5 font-medium text-[#0F172A]">{rec.actualClass}</td>
                    <td className="py-2.5 text-right font-mono tabular-nums text-[#1E4E8C]">
                      {rec.actualTenYearRisk.toFixed(1)}%
                    </td>
                    <td className="py-2.5 text-right">
                      <button
                        type="button"
                        onClick={() => onLoadPatient(rec)}
                        className="text-xs font-medium text-[#1E4E8C] hover:underline cursor-pointer whitespace-nowrap"
                      >
                        Predict →
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
