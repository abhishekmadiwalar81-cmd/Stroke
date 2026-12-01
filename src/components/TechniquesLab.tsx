import { useMemo, useState } from 'react';
import { TECHNIQUE_TAXONOMY, TechniqueId } from '../data/taxonomy';
import {
  CohortRecord,
  PatientProfile,
  PreprocessingConfig,
  STROKE_CLASSES,
  evaluateMultiClassCohort,
  runGraphicalModel,
  runLargeScaleLearning,
  runMultitaskLearning,
  runOneClassAnalysis,
  runPreprocessing,
  runRegressionAnalysis,
  runSemiSupervisedLearning,
  runStructuredOutput,
} from '../engine/strokeMiningEngine';

interface TechniquesLabProps {
  cohort: CohortRecord[];
  patient: PatientProfile;
  activeTechnique: TechniqueId;
  onSelectTechnique: (tech: TechniqueId) => void;
  preprocessingConfig: PreprocessingConfig;
  onUpdatePreprocessing: (next: PreprocessingConfig) => void;
}

const LAB_TECHNIQUES: TechniqueId[] = [
  'preprocessing',
  'multi-class',
  'one-class',
  'regression',
  'multitask',
  'semi-supervised',
  'large-scale',
  'structured-output',
  'graphical',
];

export function TechniquesLab({
  cohort,
  patient,
  activeTechnique,
  onSelectTechnique,
  preprocessingConfig,
  onUpdatePreprocessing,
}: TechniquesLabProps) {
  const safeTech: TechniqueId = LAB_TECHNIQUES.includes(activeTechnique)
    ? activeTechnique
    : 'preprocessing';
  const techDef = TECHNIQUE_TAXONOMY.find((t) => t.id === safeTech)!;

  // Per-technique interactive state
  const [mcToolkit, setMcToolkit] = useState('weka-shogun');
  const [ocToolkit, setOcToolkit] = useState('pyml-sklearn');
  const [ocNu, setOcNu] = useState(0.08);
  const [regToolkit, setRegToolkit] = useState('shogun-torch3');
  const [mtLambda, setMtLambda] = useState(0.55);
  const [semiRatio, setSemiRatio] = useState(0.25);
  const [semiConf, setSemiConf] = useState(0.82);
  const [lsStreamSize, setLsStreamSize] = useState(250000);
  const [lsBatchSize, setLsBatchSize] = useState(256);
  const [lsLr, setLsLr] = useState(0.025);
  const [structToolkit, setStructToolkit] = useState<'nieme' | 'shogun'>('shogun');
  const [graphToolkit, setGraphToolkit] = useState('nieme-weka');
  const [selectedGraphNode, setSelectedGraphNode] = useState<string>('afib');

  const prepResult = useMemo(
    () => runPreprocessing(cohort, preprocessingConfig),
    [cohort, preprocessingConfig],
  );

  const mcPairings = TECHNIQUE_TAXONOMY.find((t) => t.id === 'multi-class')!.pairings;
  const mcEval = useMemo(() => {
    const label = mcPairings.find((p) => p.id === mcToolkit)?.label ?? 'Weka & Shogun';
    return evaluateMultiClassCohort(cohort, mcToolkit, label, preprocessingConfig);
  }, [cohort, mcToolkit, mcPairings, preprocessingConfig]);

  const ocResult = useMemo(
    () => runOneClassAnalysis(cohort, patient, ocToolkit, ocNu),
    [cohort, patient, ocToolkit, ocNu],
  );

  const regPairings = TECHNIQUE_TAXONOMY.find((t) => t.id === 'regression')!.pairings;
  const regResult = useMemo(() => {
    const label = regPairings.find((p) => p.id === regToolkit)?.label ?? 'Shogun & Torch 3';
    return runRegressionAnalysis(cohort, patient, regToolkit, label);
  }, [cohort, patient, regToolkit, regPairings]);

  const allRegMetrics = useMemo(
    () => regPairings.map((p) => runRegressionAnalysis(cohort, patient, p.id, p.label)),
    [cohort, patient, regPairings],
  );

  const mtResult = useMemo(() => runMultitaskLearning(patient, mtLambda), [patient, mtLambda]);
  const semiResult = useMemo(
    () => runSemiSupervisedLearning(cohort, semiRatio, semiConf),
    [cohort, semiRatio, semiConf],
  );
  const lsResult = useMemo(
    () => runLargeScaleLearning(lsStreamSize, lsBatchSize, lsLr),
    [lsStreamSize, lsBatchSize, lsLr],
  );
  const structResult = useMemo(
    () => runStructuredOutput(patient, structToolkit),
    [patient, structToolkit],
  );
  const graphResult = useMemo(
    () => runGraphicalModel(cohort, graphToolkit),
    [cohort, graphToolkit],
  );

  return (
    <div className="space-y-8 pb-16">
      <div className="border-b border-[#DDE3EC] pb-5">
        <h1 className="font-serif text-3xl font-semibold text-[#0F172A]">
          Interactive Data Mining Techniques Lab
        </h1>
        <p className="mt-1 text-sm text-[#475569]">
          Select any paradigm to configure toolkit adapters, inspect mathematical objectives, and execute live computations on the 240-patient stroke cohort.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        {/* Left Technique Navigation Rail */}
        <aside className="lg:col-span-3 bg-white border border-[#DDE3EC] divide-y divide-[#DDE3EC]">
          {LAB_TECHNIQUES.map((tid) => {
            const def = TECHNIQUE_TAXONOMY.find((t) => t.id === tid)!;
            const active = tid === safeTech;
            return (
              <button
                key={tid}
                type="button"
                onClick={() => onSelectTechnique(tid)}
                className={`w-full text-left px-4 py-3.5 transition-colors cursor-pointer ${
                  active ? 'bg-[#0F172A] text-white' : 'bg-white text-[#0F172A] hover:bg-[#F6F7F9]'
                }`}
              >
                <div className="flex items-baseline justify-between gap-2">
                  <span className="text-sm font-medium">{def.shortTitle}</span>
                  <span
                    className={`font-mono text-[11px] tabular-nums ${
                      active ? 'text-slate-300' : 'text-[#64748B]'
                    }`}
                  >
                    {def.index}
                  </span>
                </div>
                <p
                  className={`mt-1 text-[11px] truncate ${
                    active ? 'text-slate-300' : 'text-[#64748B]'
                  }`}
                >
                  {def.tools.join(' · ')}
                </p>
              </button>
            );
          })}
        </aside>

        {/* Right Computational Viewport */}
        <section className="lg:col-span-9 space-y-6">
          {/* Technique Specification Header */}
          <div className="bg-white border border-[#DDE3EC] p-6">
            <div className="flex flex-col sm:flex-row sm:items-baseline justify-between gap-2">
              <h2 className="font-serif text-2xl font-semibold text-[#0F172A]">
                {techDef.index}. {techDef.title}
              </h2>
              <span className="text-xs font-mono text-[#1E4E8C] whitespace-nowrap">
                {techDef.pairings.length} Toolkit {techDef.pairings.length === 1 ? 'Adapter' : 'Adapters'}
              </span>
            </div>
            <p className="mt-2 text-sm text-[#475569] leading-relaxed">{techDef.clinicalPurpose}</p>
            <div className="mt-4 pt-3 border-t border-[#DDE3EC] flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-mono text-[#0F172A] bg-[#F6F7F9] px-2.5 py-1 border border-[#DDE3EC]">
                {techDef.mathematicalObjective}
              </span>
              <span className="text-[#64748B]">
                Frameworks: <strong className="font-medium text-[#0F172A]">{techDef.pairings.map((p) => p.label).join(' · ')}</strong>
              </span>
            </div>
          </div>

          {/* 01. PREPROCESSING */}
          {safeTech === 'preprocessing' && (
            <div className="space-y-6">
              <div className="bg-white border border-[#DDE3EC] p-6 grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-5">
                <div>
                  <label htmlFor="prep-tool" className="block text-xs font-medium text-[#0F172A] mb-1.5">
                    Toolkit Pipeline
                  </label>
                  <select
                    id="prep-tool"
                    value={preprocessingConfig.toolkitId}
                    onChange={(e) =>
                      onUpdatePreprocessing({ ...preprocessingConfig, toolkitId: e.target.value })
                    }
                    className="w-full px-3 py-2 text-xs bg-[#F6F7F9] border border-[#DDE3EC]"
                  >
                    {techDef.pairings.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.label}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label htmlFor="prep-imp" className="block text-xs font-medium text-[#0F172A] mb-1.5">
                    Missing BMI Imputation
                  </label>
                  <select
                    id="prep-imp"
                    value={preprocessingConfig.imputation}
                    onChange={(e) =>
                      onUpdatePreprocessing({
                        ...preprocessingConfig,
                        imputation: e.target.value as 'median' | 'knn',
                      })
                    }
                    className="w-full px-3 py-2 text-xs bg-[#F6F7F9] border border-[#DDE3EC]"
                  >
                    <option value="knn">KNN Neighborhood (k=5)</option>
                    <option value="median">Cohort Median Imputation</option>
                  </select>
                </div>

                <div>
                  <label htmlFor="prep-scale" className="block text-xs font-medium text-[#0F172A] mb-1.5">
                    Feature Scaling
                  </label>
                  <select
                    id="prep-scale"
                    value={preprocessingConfig.scaling}
                    onChange={(e) =>
                      onUpdatePreprocessing({
                        ...preprocessingConfig,
                        scaling: e.target.value as 'zscore' | 'minmax' | 'robust',
                      })
                    }
                    className="w-full px-3 py-2 text-xs bg-[#F6F7F9] border border-[#DDE3EC]"
                  >
                    <option value="zscore">Z-Score Standardization</option>
                    <option value="minmax">Min-Max [0, 1]</option>
                    <option value="robust">Robust IQR Scaling</option>
                  </select>
                </div>

                <div className="flex flex-col justify-between gap-2">
                  <button
                    type="button"
                    onClick={() =>
                      onUpdatePreprocessing({
                        ...preprocessingConfig,
                        smote: !preprocessingConfig.smote,
                      })
                    }
                    className={`px-3 py-2 text-xs font-medium border cursor-pointer text-left ${
                      preprocessingConfig.smote
                        ? 'bg-[#EEF4FB] border-[#1E4E8C] text-[#1E4E8C]'
                        : 'bg-[#F6F7F9] border-[#DDE3EC] text-[#475569]'
                    }`}
                  >
                    Weka SMOTE Balancing: {preprocessingConfig.smote ? 'Enabled' : 'Off'}
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      onUpdatePreprocessing({
                        ...preprocessingConfig,
                        featureSelection:
                          preprocessingConfig.featureSelection === 'all' ? 'info_gain' : 'all',
                      })
                    }
                    className={`px-3 py-2 text-xs font-medium border cursor-pointer text-left ${
                      preprocessingConfig.featureSelection === 'info_gain'
                        ? 'bg-[#EEF4FB] border-[#1E4E8C] text-[#1E4E8C]'
                        : 'bg-[#F6F7F9] border-[#DDE3EC] text-[#475569]'
                    }`}
                  >
                    Info-Gain Filter: {preprocessingConfig.featureSelection === 'info_gain' ? 'Top 7' : 'All 10'}
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-12 gap-6">
                {/* Feature Information Gain Table */}
                <div className="md:col-span-7 bg-white border border-[#DDE3EC] p-6">
                  <div className="flex items-center justify-between mb-4">
                    <h3 className="text-sm font-semibold text-[#0F172A]">
                      Biomarker Information Gain & Conditioning
                    </h3>
                    <span className="font-mono text-xs text-[#64748B] tabular-nums">
                      {prepResult.imputedCount} missing BMI records repaired
                    </span>
                  </div>
                  <div className="space-y-3">
                    {[...prepResult.featureStats]
                      .sort((a, b) => b.infoGain - a.infoGain)
                      .map((stat) => (
                        <div key={stat.key} className={stat.selected ? '' : 'opacity-45'}>
                          <div className="flex items-center justify-between text-xs mb-1">
                            <span className="font-medium text-[#0F172A]">
                              {stat.label}{' '}
                              <span className="text-[#64748B] font-normal">
                                (μ={stat.mean}, σ={stat.std} {stat.unit})
                              </span>
                            </span>
                            <span className="font-mono tabular-nums text-[#1E4E8C]">
                              IG {stat.infoGain.toFixed(4)}
                            </span>
                          </div>
                          <div className="h-1.5 w-full bg-[#EFF2F6]">
                            <div
                              className="h-full bg-[#1E4E8C]"
                              style={{ width: `${Math.min(100, stat.infoGain * 420)}%` }}
                            />
                          </div>
                        </div>
                      ))}
                  </div>
                </div>

                {/* Class Balance Comparison */}
                <div className="md:col-span-5 bg-white border border-[#DDE3EC] p-6 flex flex-col justify-between space-y-5">
                  <div>
                    <h3 className="text-sm font-semibold text-[#0F172A]">
                      Subtype Distribution (SMOTE Effect)
                    </h3>
                    <p className="text-xs text-[#64748B] mt-1">
                      Synthetic minority records synthesized: <strong className="font-mono text-[#0F172A]">+{prepResult.syntheticSmoteCount}</strong>
                    </p>
                  </div>

                  <div className="space-y-4">
                    {STROKE_CLASSES.map((cls) => {
                      const before = prepResult.classDistributionBefore[cls];
                      const after = prepResult.classDistributionAfter[cls];
                      return (
                        <div key={cls} className="space-y-1">
                          <div className="flex justify-between text-xs">
                            <span className="font-medium text-[#0F172A]">{cls}</span>
                            <span className="font-mono tabular-nums text-[#475569]">
                              {before} → <strong className="text-[#0F172A]">{after}</strong>
                            </span>
                          </div>
                          <div className="grid grid-cols-2 gap-1.5">
                            <div className="h-2 bg-[#EFF2F6]">
                              <div
                                className="h-full bg-[#94A3B8]"
                                style={{ width: `${Math.min(100, (before / 150) * 100)}%` }}
                              />
                            </div>
                            <div className="h-2 bg-[#EFF2F6]">
                              <div
                                className="h-full bg-[#B9382C]"
                                style={{ width: `${Math.min(100, (after / 150) * 100)}%` }}
                              />
                            </div>
                          </div>
                        </div>
                      );
                    })}
                  </div>

                  <p className="text-[11px] text-[#64748B] border-t border-[#DDE3EC] pt-3">
                    Changes made here automatically propagate to the Live Predictor, Multi-Class evaluator, and Stratified K-Fold Test Benchmark.
                  </p>
                </div>
              </div>
            </div>
          )}

          {/* 02. MULTI-CLASS CLASSIFICATION */}
          {safeTech === 'multi-class' && (
            <div className="space-y-6">
              <div className="bg-white border border-[#DDE3EC] p-5 flex flex-wrap items-center gap-2">
                {mcPairings.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => setMcToolkit(p.id)}
                    className={`px-3.5 py-2 text-xs font-medium border transition-colors cursor-pointer whitespace-nowrap ${
                      mcToolkit === p.id
                        ? 'bg-[#1E4E8C] text-white border-[#1E4E8C]'
                        : 'bg-[#F6F7F9] text-[#475569] border-[#DDE3EC] hover:border-[#0F172A]'
                    }`}
                  >
                    {p.label}
                  </button>
                ))}
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 bg-white border border-[#DDE3EC] divide-y sm:divide-y-0 sm:divide-x divide-[#DDE3EC]">
                <div className="p-5">
                  <p className="text-xs text-[#64748B]">Overall Accuracy</p>
                  <p className="mt-1 font-mono tabular-nums text-2xl font-semibold text-[#0F172A]">
                    {mcEval.accuracy.toFixed(1)}%
                  </p>
                </div>
                <div className="p-5">
                  <p className="text-xs text-[#64748B]">Macro F1-Score</p>
                  <p className="mt-1 font-mono tabular-nums text-2xl font-semibold text-[#1E4E8C]">
                    {mcEval.macroF1.toFixed(1)}%
                  </p>
                </div>
                <div className="p-5">
                  <p className="text-xs text-[#64748B]">Weighted Precision</p>
                  <p className="mt-1 font-mono tabular-nums text-2xl font-semibold text-[#0F172A]">
                    {mcEval.weightedPrecision.toFixed(1)}%
                  </p>
                </div>
                <div className="p-5">
                  <p className="text-xs text-[#64748B]">Weighted Recall</p>
                  <p className="mt-1 font-mono tabular-nums text-2xl font-semibold text-[#0F172A]">
                    {mcEval.weightedRecall.toFixed(1)}%
                  </p>
                </div>
              </div>

              <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
                {/* 4x4 Confusion Matrix Heatmap */}
                <div className="xl:col-span-6 bg-white border border-[#DDE3EC] p-6">
                  <h3 className="text-sm font-semibold text-[#0F172A] mb-1">
                    4×4 Clinical Confusion Matrix
                  </h3>
                  <p className="text-xs text-[#64748B] mb-4">
                    Rows: Ground Truth Cohort Subtype · Columns: Predicted Subtype ({mcEval.toolkitLabel})
                  </p>
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs border-collapse">
                      <thead>
                        <tr>
                          <th className="p-2 text-left text-[#64748B] font-normal">Actual \ Pred</th>
                          {STROKE_CLASSES.map((c) => (
                            <th key={c} className="p-2 text-center font-medium text-[#0F172A]">
                              {c === 'Hemorrhagic' ? 'Hemor.' : c}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {mcEval.confusionMatrix.map((row, rIdx) => {
                          const rowSum = row.reduce((a, b) => a + b, 0) || 1;
                          return (
                            <tr key={STROKE_CLASSES[rIdx]} className="border-t border-[#DDE3EC]">
                              <td className="p-2 font-medium text-[#0F172A] whitespace-nowrap">
                                {STROKE_CLASSES[rIdx]}
                              </td>
                              {row.map((val, cIdx) => {
                                const ratio = val / rowSum;
                                const isDiag = rIdx === cIdx;
                                const bg = isDiag
                                  ? `rgba(30, 78, 140, ${Math.max(0.08, ratio * 0.85)})`
                                  : val > 0
                                  ? `rgba(185, 56, 44, ${Math.min(0.45, ratio * 0.9)})`
                                  : '#F8FAFC';
                                const textCol = isDiag && ratio > 0.45 ? '#FFFFFF' : '#0F172A';
                                return (
                                  <td
                                    key={cIdx}
                                    style={{ backgroundColor: bg, color: textCol }}
                                    className="p-3 text-center font-mono tabular-nums font-semibold border border-white"
                                  >
                                    {val}
                                  </td>
                                );
                              })}
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* Per-Class Precision/Recall/F1 */}
                <div className="xl:col-span-6 bg-white border border-[#DDE3EC] p-6">
                  <h3 className="text-sm font-semibold text-[#0F172A] mb-1">
                    Per-Subtype Classification Report
                  </h3>
                  <p className="text-xs text-[#64748B] mb-4">
                    Algorithm: {mcPairings.find((p) => p.id === mcToolkit)?.algorithm}
                  </p>
                  <table className="w-full text-xs">
                    <thead>
                      <tr className="border-b border-[#DDE3EC] text-[#64748B]">
                        <th className="py-2 text-left font-medium">Subtype</th>
                        <th className="py-2 text-right font-medium">Precision</th>
                        <th className="py-2 text-right font-medium">Recall</th>
                        <th className="py-2 text-right font-medium">F1-Score</th>
                        <th className="py-2 text-right font-medium">Support</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#DDE3EC]">
                      {mcEval.perClassMetrics.map((m) => (
                        <tr key={m.cls}>
                          <td className="py-3 font-medium text-[#0F172A]">{m.cls}</td>
                          <td className="py-3 text-right font-mono tabular-nums">{m.precision.toFixed(1)}%</td>
                          <td className="py-3 text-right font-mono tabular-nums">{m.recall.toFixed(1)}%</td>
                          <td className="py-3 text-right font-mono tabular-nums font-semibold text-[#1E4E8C]">
                            {m.f1.toFixed(1)}%
                          </td>
                          <td className="py-3 text-right font-mono tabular-nums text-[#64748B]">{m.support}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}

          {/* 03. ONE-CLASS CLASSIFICATION */}
          {safeTech === 'one-class' && (
            <div className="space-y-6">
              <div className="bg-white border border-[#DDE3EC] p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                <div className="flex flex-wrap items-center gap-2">
                  {techDef.pairings.map((p) => (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => setOcToolkit(p.id)}
                      className={`px-3.5 py-2 text-xs font-medium border cursor-pointer whitespace-nowrap ${
                        ocToolkit === p.id
                          ? 'bg-[#1E4E8C] text-white border-[#1E4E8C]'
                          : 'bg-[#F6F7F9] text-[#475569] border-[#DDE3EC]'
                      }`}
                    >
                      {p.label}
                    </button>
                  ))}
                </div>

                <div className="flex items-center gap-3 min-w-[240px]">
                  <label htmlFor="nu-slider" className="text-xs font-medium text-[#0F172A] whitespace-nowrap">
                    Outlier ν: <span className="font-mono tabular-nums">{ocNu.toFixed(2)}</span>
                  </label>
                  <input
                    id="nu-slider"
                    type="range"
                    min={0.03}
                    max={0.22}
                    step={0.01}
                    value={ocNu}
                    onChange={(e) => setOcNu(Number(e.target.value))}
                    className="w-full"
                  />
                </div>
              </div>

              <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
                {/* 2D Decision Hypersphere SVG */}
                <div className="xl:col-span-8 bg-white border border-[#DDE3EC] p-6">
                  <div className="flex items-center justify-between mb-3">
                    <h3 className="text-sm font-semibold text-[#0F172A]">
                      One-Class Kernel Decision Boundary (Vascular vs Metabolic Plane)
                    </h3>
                    <span className="text-xs font-mono text-[#64748B] tabular-nums">
                      {ocResult.detectedOutliers} outliers / {cohort.length} records
                    </span>
                  </div>

                  <svg viewBox="0 0 600 340" className="w-full h-auto bg-[#F9FAFC] border border-[#DDE3EC]">
                    {/* Coordinate Hairlines */}
                    <line x1="300" y1="20" x2="300" y2="320" stroke="#DDE3EC" strokeDasharray="3 3" />
                    <line x1="20" y1="170" x2="580" y2="170" stroke="#DDE3EC" strokeDasharray="3 3" />
                    {/* One-Class Hypersphere Contour */}
                    <ellipse
                      cx="300"
                      cy="170"
                      rx={Math.max(85, 195 - ocNu * 380)}
                      ry={Math.max(55, 122 - ocNu * 220)}
                      fill="rgba(30, 78, 140, 0.06)"
                      stroke="#1E4E8C"
                      strokeWidth="1.5"
                      strokeDasharray="6 4"
                    />
                    {/* Cohort Points */}
                    {ocResult.points.map((pt) => {
                      const cx = Math.max(24, Math.min(576, 300 + pt.x * 68));
                      const cy = Math.max(24, Math.min(316, 170 - pt.y * 46));
                      return (
                        <circle
                          key={pt.id}
                          cx={cx}
                          cy={cy}
                          r={pt.isOutlier ? 4.2 : 3}
                          fill={pt.isOutlier ? '#B9382C' : '#1E4E8C'}
                          fillOpacity={pt.isOutlier ? 0.85 : 0.45}
                        />
                      );
                    })}
                    {/* Active Patient Marker */}
                    {(() => {
                      const px = Math.max(28, Math.min(572, 300 + ocResult.patientPoint.x * 68));
                      const py = Math.max(28, Math.min(312, 170 - ocResult.patientPoint.y * 46));
                      return (
                        <g>
                          <line x1={px - 10} y1={py} x2={px + 10} y2={py} stroke="#0F172A" strokeWidth="1.5" />
                          <line x1={px} y1={py - 10} x2={px} y2={py + 10} stroke="#0F172A" strokeWidth="1.5" />
                          <circle cx={px} cy={py} r="6.5" fill="none" stroke="#B9382C" strokeWidth="2" />
                        </g>
                      );
                    })()}
                    <text x="30" y="330" fontSize="10" fill="#64748B" fontFamily="IBM Plex Mono">
                      PC1: Vascular Hemodynamic Load (Age + Systolic BP) →
                    </text>
                    <text x="16" y="30" fontSize="10" fill="#64748B" fontFamily="IBM Plex Mono">
                      ↑ PC2: Metabolic Dispersion (Glucose + LDL + BMI)
                    </text>
                  </svg>
                </div>

                <div className="xl:col-span-4 bg-white border border-[#DDE3EC] p-6 space-y-5">
                  <div>
                    <p className="text-xs text-[#64748B]">Active Patient Novelty Diagnosis</p>
                    <p
                      className={`mt-1.5 font-serif text-xl font-semibold ${
                        ocResult.isAnomaly ? 'text-[#B9382C]' : 'text-[#0F6E6E]'
                      }`}
                    >
                      {ocResult.anomalyLabel}
                    </p>
                  </div>
                  <div className="space-y-2.5 border-t border-[#DDE3EC] pt-4 text-xs">
                    <div className="flex justify-between">
                      <span className="text-[#64748B]">Decision Function f(x)</span>
                      <span className="font-mono tabular-nums font-semibold text-[#0F172A]">
                        {ocResult.patientScore >= 0 ? '+' : ''}
                        {ocResult.patientScore.toFixed(3)}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-[#64748B]">Mahalanobis Distance</span>
                      <span className="font-mono tabular-nums text-[#0F172A]">
                        {ocResult.mahalanobisDistance.toFixed(2)} σ
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-[#64748B]">Cohort Inlier Rate</span>
                      <span className="font-mono tabular-nums text-[#0F172A]">{ocResult.inlierRate}%</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-[#64748B]">RBF Boundary ρ</span>
                      <span className="font-mono tabular-nums text-[#0F172A]">{ocResult.threshold}</span>
                    </div>
                  </div>
                  <p className="text-xs text-[#64748B] leading-relaxed border-t border-[#DDE3EC] pt-4">
                    Select the <strong>Cryptogenic Young Outlier</strong> preset in the Live Predictor to see the crosshair jump outside the One-Class hypersphere.
                  </p>
                </div>
              </div>
            </div>
          )}

          {/* 04. REGRESSION */}
          {safeTech === 'regression' && (
            <div className="space-y-6">
              <div className="bg-white border border-[#DDE3EC] p-5 flex flex-wrap items-center gap-2">
                {regPairings.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => setRegToolkit(p.id)}
                    className={`px-3 py-1.5 text-xs font-medium border cursor-pointer whitespace-nowrap ${
                      regToolkit === p.id
                        ? 'bg-[#1E4E8C] text-white border-[#1E4E8C]'
                        : 'bg-[#F6F7F9] text-[#475569] border-[#DDE3EC]'
                    }`}
                  >
                    {p.label}
                  </button>
                ))}
              </div>

              <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
                {/* Actual vs Predicted Scatter SVG */}
                <div className="xl:col-span-7 bg-white border border-[#DDE3EC] p-6">
                  <div className="flex items-center justify-between mb-3">
                    <h3 className="text-sm font-semibold text-[#0F172A]">
                      10-Year Stroke Hazard: Actual vs. Predicted ({regResult.toolkitLabel})
                    </h3>
                    <span className="font-mono text-xs text-[#1E4E8C] tabular-nums">
                      R² = {regResult.r2.toFixed(3)}
                    </span>
                  </div>
                  <svg viewBox="0 0 540 310" className="w-full h-auto bg-[#F9FAFC] border border-[#DDE3EC]">
                    {/* Ideal Identity Diagonal */}
                    <line x1="45" y1="270" x2="510" y2="25" stroke="#B9382C" strokeWidth="1.25" strokeDasharray="5 4" />
                    <line x1="45" y1="270" x2="510" y2="270" stroke="#CBD5E1" />
                    <line x1="45" y1="25" x2="45" y2="270" stroke="#CBD5E1" />
                    {regResult.scatterPoints.slice(0, 140).map((pt) => {
                      const cx = 45 + (pt.actual / 100) * 465;
                      const cy = 270 - (pt.predicted / 100) * 245;
                      return (
                        <circle
                          key={pt.id}
                          cx={cx}
                          cy={cy}
                          r="3"
                          fill={pt.cls === 'No Stroke' ? '#64748B' : '#1E4E8C'}
                          fillOpacity="0.6"
                        />
                      );
                    })}
                    <text x="200" y="298" fontSize="10" fill="#64748B" fontFamily="IBM Plex Mono">
                      Actual 10-Year Vascular Risk (%)
                    </text>
                    <text x="14" y="18" fontSize="10" fill="#64748B" fontFamily="IBM Plex Mono">
                      Predicted (%)
                    </text>
                  </svg>
                </div>

                {/* All 7 Regression Toolkit Leaderboard */}
                <div className="xl:col-span-5 bg-white border border-[#DDE3EC] p-6">
                  <h3 className="text-sm font-semibold text-[#0F172A] mb-3">
                    7-Toolkit Regression Benchmark
                  </h3>
                  <table className="w-full text-xs">
                    <thead>
                      <tr className="border-b border-[#DDE3EC] text-[#64748B]">
                        <th className="py-2 text-left font-medium">Framework</th>
                        <th className="py-2 text-right font-medium">R²</th>
                        <th className="py-2 text-right font-medium">RMSE</th>
                        <th className="py-2 text-right font-medium">MAE</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#DDE3EC]">
                      {allRegMetrics.map((m) => (
                        <tr
                          key={m.toolkitId}
                          onClick={() => setRegToolkit(m.toolkitId)}
                          className={`cursor-pointer ${
                            m.toolkitId === regToolkit ? 'bg-[#EEF4FB] font-semibold' : 'hover:bg-[#F6F7F9]'
                          }`}
                        >
                          <td className="py-2.5 text-[#0F172A]">{m.toolkitLabel}</td>
                          <td className="py-2.5 text-right font-mono tabular-nums text-[#1E4E8C]">
                            {m.r2.toFixed(3)}
                          </td>
                          <td className="py-2.5 text-right font-mono tabular-nums">{m.rmse.toFixed(2)}</td>
                          <td className="py-2.5 text-right font-mono tabular-nums">{m.mae.toFixed(2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}

          {/* 05. MULTITASK LEARNING (SHOGUN) */}
          {safeTech === 'multitask' && (
            <div className="space-y-6">
              <div className="bg-white border border-[#DDE3EC] p-6 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                <div>
                  <h3 className="text-sm font-semibold text-[#0F172A]">
                    Shogun Shared-Subspace Regularization (λ L2,1)
                  </h3>
                  <p className="text-xs text-[#64748B] mt-0.5">
                    Controls feature-weight coupling across Acute Risk, 90-Day mRS Recovery, and 1-Year Recurrence.
                  </p>
                </div>
                <div className="flex items-center gap-3 min-w-[250px]">
                  <span className="font-mono text-xs tabular-nums text-[#1E4E8C] font-semibold">
                    λ = {mtLambda.toFixed(2)}
                  </span>
                  <input
                    type="range"
                    min={0.05}
                    max={1.0}
                    step={0.05}
                    value={mtLambda}
                    onChange={(e) => setMtLambda(Number(e.target.value))}
                    className="w-full"
                  />
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-3 bg-white border border-[#DDE3EC] divide-y md:divide-y-0 md:divide-x divide-[#DDE3EC]">
                <div className="p-6">
                  <p className="text-xs text-[#64748B]">Task 1 · Acute Stroke Risk</p>
                  <p className="mt-2 font-mono tabular-nums text-3xl font-semibold text-[#0F172A]">
                    {mtResult.acuteRiskProb.toFixed(1)}%
                  </p>
                  <p className="mt-2 text-xs font-mono tabular-nums text-[#0F6E6E]">
                    MSE: {mtResult.singleTaskMSE.acute} → {mtResult.multitaskMSE.acute}
                  </p>
                </div>
                <div className="p-6">
                  <p className="text-xs text-[#64748B]">Task 2 · 90-Day Disability (mRS)</p>
                  <p className="mt-2 font-mono tabular-nums text-3xl font-semibold text-[#0F172A]">
                    {mtResult.expectedMRS90.toFixed(2)}
                    <span className="text-xs text-[#64748B] ml-1">/ 6.0</span>
                  </p>
                  <p className="mt-2 text-xs font-mono tabular-nums text-[#0F6E6E]">
                    MSE: {mtResult.singleTaskMSE.mrs} → {mtResult.multitaskMSE.mrs}
                  </p>
                </div>
                <div className="p-6">
                  <p className="text-xs text-[#64748B]">Task 3 · 1-Year Recurrence</p>
                  <p className="mt-2 font-mono tabular-nums text-3xl font-semibold text-[#B9382C]">
                    {mtResult.recurrenceRisk1Yr.toFixed(1)}%
                  </p>
                  <p className="mt-2 text-xs font-mono tabular-nums text-[#0F6E6E]">
                    MSE: {mtResult.singleTaskMSE.recurrence} → {mtResult.multitaskMSE.recurrence}
                  </p>
                </div>
              </div>

              <div className="bg-white border border-[#DDE3EC] p-6">
                <h3 className="text-sm font-semibold text-[#0F172A] mb-4">
                  Jointly Learned Feature Loadings Matrix (Shogun CMultitaskL12Logistic)
                </h3>
                <table className="w-full text-xs">
                  <thead>
                    <tr className="border-b border-[#DDE3EC] text-[#64748B]">
                      <th className="py-2 text-left font-medium">Biomarker</th>
                      <th className="py-2 text-right font-medium">Acute Weight</th>
                      <th className="py-2 text-right font-medium">90-Day mRS Weight</th>
                      <th className="py-2 text-right font-medium">Recurrence Weight</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#DDE3EC]">
                    {mtResult.sharedWeights.map((w) => (
                      <tr key={w.feature}>
                        <td className="py-2.5 font-medium text-[#0F172A]">{w.feature}</td>
                        <td className="py-2.5 text-right font-mono tabular-nums text-[#1E4E8C]">{w.acute.toFixed(2)}</td>
                        <td className="py-2.5 text-right font-mono tabular-nums text-[#0F172A]">{w.mrs.toFixed(2)}</td>
                        <td className="py-2.5 text-right font-mono tabular-nums text-[#B9382C]">{w.recurrence.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* 06. SEMI-SUPERVISED LEARNING (SCIKIT-LEARN) */}
          {safeTech === 'semi-supervised' && (
            <div className="space-y-6">
              <div className="bg-white border border-[#DDE3EC] p-6 grid grid-cols-1 md:grid-cols-2 gap-6">
                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <span className="font-medium text-[#0F172A]">Verified Labeled Cohort Fraction</span>
                    <span className="font-mono tabular-nums text-[#1E4E8C] font-semibold">
                      {Math.round(semiRatio * 100)}% ({semiResult.initialLabeled} labeled / {semiResult.totalUnlabeled} unlabeled)
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.1}
                    max={0.8}
                    step={0.05}
                    value={semiRatio}
                    onChange={(e) => setSemiRatio(Number(e.target.value))}
                    className="w-full"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <span className="font-medium text-[#0F172A]">Pseudo-Label Confidence Threshold (τ)</span>
                    <span className="font-mono tabular-nums text-[#1E4E8C] font-semibold">
                      {semiConf.toFixed(2)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.65}
                    max={0.95}
                    step={0.01}
                    value={semiConf}
                    onChange={(e) => setSemiConf(Number(e.target.value))}
                    className="w-full"
                  />
                </div>
              </div>

              <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
                <div className="xl:col-span-7 bg-white border border-[#DDE3EC] p-6">
                  <div className="flex items-center justify-between mb-3">
                    <h3 className="text-sm font-semibold text-[#0F172A]">
                      Self-Training & LabelSpreading Accuracy Gain (Scikit-Learn)
                    </h3>
                    <span className="text-xs font-mono text-[#0F6E6E] tabular-nums">
                      +{semiResult.pseudoLabeledCount} records propagated
                    </span>
                  </div>
                  <svg viewBox="0 0 540 260" className="w-full h-auto bg-[#F9FAFC] border border-[#DDE3EC]">
                    {/* Horizontal grid */}
                    {[65, 75, 85, 95].map((acc) => {
                      const y = 230 - ((acc - 60) / 40) * 200;
                      return (
                        <g key={acc}>
                          <line x1="45" y1={y} x2="510" y2={y} stroke="#E2E8F0" />
                          <text x="10" y={y + 4} fontSize="10" fill="#64748B" fontFamily="IBM Plex Mono">
                            {acc}%
                          </text>
                        </g>
                      );
                    })}
                    {/* Supervised baseline dashed line */}
                    <polyline
                      fill="none"
                      stroke="#64748B"
                      strokeWidth="1.5"
                      strokeDasharray="5 4"
                      points={semiResult.iterations
                        .map((it, idx) => `${55 + idx * 88},${230 - ((it.supervisedOnlyAcc - 60) / 40) * 200}`)
                        .join(' ')}
                    />
                    {/* Semi-Supervised gain solid line */}
                    <polyline
                      fill="none"
                      stroke="#1E4E8C"
                      strokeWidth="2.5"
                      points={semiResult.iterations
                        .map((it, idx) => `${55 + idx * 88},${230 - ((it.semiSupervisedAcc - 60) / 40) * 200}`)
                        .join(' ')}
                    />
                    {semiResult.iterations.map((it, idx) => {
                      const x = 55 + idx * 88;
                      const y = 230 - ((it.semiSupervisedAcc - 60) / 40) * 200;
                      return (
                        <g key={it.step}>
                          <circle cx={x} cy={y} r="4" fill="#1E4E8C" />
                          <text x={x - 12} y="250" fontSize="10" fill="#64748B" fontFamily="IBM Plex Mono">
                            It {it.step}
                          </text>
                        </g>
                      );
                    })}
                  </svg>
                </div>

                <div className="xl:col-span-5 bg-white border border-[#DDE3EC] p-6">
                  <h3 className="text-sm font-semibold text-[#0F172A] mb-3">
                    Iterative Propagation Log
                  </h3>
                  <table className="w-full text-xs">
                    <thead>
                      <tr className="border-b border-[#DDE3EC] text-[#64748B]">
                        <th className="py-2 text-left">Round</th>
                        <th className="py-2 text-right">Added</th>
                        <th className="py-2 text-right">Sup. Only</th>
                        <th className="py-2 text-right">Semi-Sup</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#DDE3EC]">
                      {semiResult.iterations.map((it) => (
                        <tr key={it.step}>
                          <td className="py-2.5 font-mono text-[#0F172A]">Iter {it.step}</td>
                          <td className="py-2.5 text-right font-mono tabular-nums text-[#64748B]">
                            +{it.newlyAdded}
                          </td>
                          <td className="py-2.5 text-right font-mono tabular-nums">{it.supervisedOnlyAcc}%</td>
                          <td className="py-2.5 text-right font-mono tabular-nums font-semibold text-[#1E4E8C]">
                            {it.semiSupervisedAcc}%
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}

          {/* 07. LARGE SCALE LEARNING (MLPY, NIEME, DLIB & SHOGUN) */}
          {safeTech === 'large-scale' && (
            <div className="space-y-6">
              <div className="bg-white border border-[#DDE3EC] p-6 grid grid-cols-1 md:grid-cols-3 gap-6">
                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <span className="font-medium text-[#0F172A]">Registry Stream Size</span>
                    <span className="font-mono tabular-nums font-semibold text-[#1E4E8C]">
                      {(lsStreamSize / 1000).toFixed(0)}k rows
                    </span>
                  </div>
                  <input
                    type="range"
                    min={25000}
                    max={500000}
                    step={25000}
                    value={lsStreamSize}
                    onChange={(e) => setLsStreamSize(Number(e.target.value))}
                    className="w-full"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <span className="font-medium text-[#0F172A]">Mini-Batch Size</span>
                    <span className="font-mono tabular-nums font-semibold text-[#1E4E8C]">{lsBatchSize}</span>
                  </div>
                  <input
                    type="range"
                    min={64}
                    max={2048}
                    step={64}
                    value={lsBatchSize}
                    onChange={(e) => setLsBatchSize(Number(e.target.value))}
                    className="w-full"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <span className="font-medium text-[#0F172A]">SGD Learning Rate (η)</span>
                    <span className="font-mono tabular-nums font-semibold text-[#1E4E8C]">{lsLr.toFixed(3)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.005}
                    max={0.09}
                    step={0.005}
                    value={lsLr}
                    onChange={(e) => setLsLr(Number(e.target.value))}
                    className="w-full"
                  />
                </div>
              </div>

              <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
                <div className="xl:col-span-7 bg-white border border-[#DDE3EC] p-6">
                  <h3 className="text-sm font-semibold text-[#0F172A] mb-3">
                    Out-of-Core Stochastic Convergence Loss (12 Streaming Epochs)
                  </h3>
                  <svg viewBox="0 0 540 260" className="w-full h-auto bg-[#F9FAFC] border border-[#DDE3EC]">
                    {[0.2, 0.4, 0.6, 0.8].map((loss) => {
                      const y = 230 - ((loss - 0.15) / 0.8) * 200;
                      return (
                        <g key={loss}>
                          <line x1="45" y1={y} x2="515" y2={y} stroke="#E2E8F0" />
                          <text x="10" y={y + 4} fontSize="10" fill="#64748B" fontFamily="IBM Plex Mono">
                            {loss.toFixed(1)}
                          </text>
                        </g>
                      );
                    })}
                    {lsResult.curves.map((curve, cIdx) => {
                      const colors = ['#64748B', '#0F6E6E', '#B9382C'];
                      return (
                        <polyline
                          key={curve.toolkitId}
                          fill="none"
                          stroke={colors[cIdx]}
                          strokeWidth={cIdx === 2 ? '2.5' : '1.8'}
                          points={curve.epochs
                            .map((pt, i) => `${52 + i * 41},${230 - ((pt.loss - 0.15) / 0.8) * 200}`)
                            .join(' ')}
                        />
                      );
                    })}
                    <text x="215" y="250" fontSize="10" fill="#64748B" fontFamily="IBM Plex Mono">
                      Streaming Pass / Epoch (1 → 12)
                    </text>
                  </svg>
                  <div className="mt-3 flex flex-wrap gap-5 text-xs text-[#475569]">
                    <span><strong className="text-[#64748B]">━</strong> MLPY</span>
                    <span><strong className="text-[#0F6E6E]">━</strong> Nieme</span>
                    <span><strong className="text-[#B9382C]">━</strong> Dlib & Shogun</span>
                  </div>
                </div>

                <div className="xl:col-span-5 bg-white border border-[#DDE3EC] p-6">
                  <h3 className="text-sm font-semibold text-[#0F172A] mb-3">
                    Throughput & Memory Profile
                  </h3>
                  <table className="w-full text-xs">
                    <thead>
                      <tr className="border-b border-[#DDE3EC] text-[#64748B]">
                        <th className="py-2 text-left">Engine</th>
                        <th className="py-2 text-right">Speed</th>
                        <th className="py-2 text-right">RAM</th>
                        <th className="py-2 text-right">AUC</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#DDE3EC]">
                      {lsResult.curves.map((c) => (
                        <tr key={c.toolkitId}>
                          <td className="py-3 font-medium text-[#0F172A]">{c.label}</td>
                          <td className="py-3 text-right font-mono tabular-nums">{c.throughputKps}k/s</td>
                          <td className="py-3 text-right font-mono tabular-nums text-[#64748B]">{c.memoryMB} MB</td>
                          <td className="py-3 text-right font-mono tabular-nums font-semibold text-[#1E4E8C]">
                            {c.finalAuc.toFixed(3)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}

          {/* 08. STRUCTURED OUTPUT LEARNING (NIEME, SHOGUN) */}
          {safeTech === 'structured-output' && (
            <div className="space-y-6">
              <div className="bg-white border border-[#DDE3EC] p-5 flex items-center justify-between gap-4">
                <div className="flex items-center gap-2">
                  {(['nieme', 'shogun'] as const).map((id) => (
                    <button
                      key={id}
                      type="button"
                      onClick={() => setStructToolkit(id)}
                      className={`px-4 py-2 text-xs font-medium border cursor-pointer ${
                        structToolkit === id
                          ? 'bg-[#1E4E8C] text-white border-[#1E4E8C]'
                          : 'bg-[#F6F7F9] text-[#475569] border-[#DDE3EC]'
                      }`}
                    >
                      {id === 'nieme' ? 'Nieme · Linear-Chain CRF' : 'Shogun · Structured SVM (SO-SVM)'}
                    </button>
                  ))}
                </div>
                <span className="font-mono text-xs tabular-nums text-[#0F172A]">
                  Joint Log-Likelihood: {structResult.jointLogLikelihood}
                </span>
              </div>

              <div className="bg-white border border-[#DDE3EC] p-6 overflow-x-auto">
                <h3 className="text-sm font-semibold text-[#0F172A] mb-4">
                  5-Stage Acute Stroke Viterbi Transition Trellis (Patient {patient.id})
                </h3>
                <div className="grid grid-cols-5 gap-4 min-w-[740px]">
                  {structResult.stages.map((stage) => (
                    <div key={stage.stageIndex} className="space-y-2.5">
                      <div className="pb-2 border-b border-[#DDE3EC]">
                        <p className="font-mono text-[11px] text-[#64748B]">Stage 0{stage.stageIndex}</p>
                        <p className="text-xs font-semibold text-[#0F172A]">{stage.stageTitle}</p>
                      </div>
                      {stage.states.map((st) => (
                        <div
                          key={st.label}
                          className={`p-3 border text-xs transition-colors ${
                            st.isOptimal
                              ? 'bg-[#EEF4FB] border-[#1E4E8C] text-[#0F172A]'
                              : 'bg-[#F9FAFC] border-[#DDE3EC] text-[#64748B]'
                          }`}
                        >
                          <p className={st.isOptimal ? 'font-semibold text-[#0F172A]' : ''}>{st.label}</p>
                          <p
                            className={`mt-1 font-mono tabular-nums text-[11px] ${
                              st.isOptimal ? 'text-[#B9382C] font-semibold' : 'text-[#64748B]'
                            }`}
                          >
                            {st.score.toFixed(1)}% {st.isOptimal ? '★ Optimal' : ''}
                          </p>
                        </div>
                      ))}
                    </div>
                  ))}
                </div>
                <p className="mt-5 pt-4 border-t border-[#DDE3EC] text-xs text-[#475569]">
                  <strong className="text-[#0F172A]">Decoded Sequence: </strong>
                  {structResult.pathSummary}
                </p>
              </div>
            </div>
          )}

          {/* 09. GRAPHICAL PROBABILISTIC MODELING */}
          {safeTech === 'graphical' && (
            <div className="space-y-6">
              <div className="bg-white border border-[#DDE3EC] p-5 flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-2">
                  {techDef.pairings.map((p) => (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => setGraphToolkit(p.id)}
                      className={`px-3 py-1.5 text-xs font-medium border cursor-pointer whitespace-nowrap ${
                        graphToolkit === p.id
                          ? 'bg-[#1E4E8C] text-white border-[#1E4E8C]'
                          : 'bg-[#F6F7F9] text-[#475569] border-[#DDE3EC]'
                      }`}
                    >
                      {p.label}
                    </button>
                  ))}
                </div>
                <span className="font-mono text-xs tabular-nums text-[#64748B]">
                  BIC: {graphResult.bicScore} · LL: {graphResult.logLikelihood}
                </span>
              </div>

              <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
                <div className="xl:col-span-8 bg-white border border-[#DDE3EC] p-6">
                  <div className="flex items-center justify-between mb-3">
                    <h3 className="text-sm font-semibold text-[#0F172A]">
                      Interactive Clinical Bayesian Dependency Network
                    </h3>
                    <span className="text-xs text-[#64748B]">Click any node to inspect conditional edges</span>
                  </div>

                  <svg viewBox="0 0 770 385" className="w-full h-auto bg-[#F9FAFC] border border-[#DDE3EC]">
                    <defs>
                      <marker
                        id="arrow-muted"
                        viewBox="0 0 10 10"
                        refX="8"
                        refY="5"
                        markerWidth="6"
                        markerHeight="6"
                        orient="auto-start-reverse"
                      >
                        <path d="M 0 1 L 10 5 L 0 9 z" fill="#94A3B8" />
                      </marker>
                      <marker
                        id="arrow-active"
                        viewBox="0 0 10 10"
                        refX="8"
                        refY="5"
                        markerWidth="6"
                        markerHeight="6"
                        orient="auto-start-reverse"
                      >
                        <path d="M 0 1 L 10 5 L 0 9 z" fill="#B9382C" />
                      </marker>
                    </defs>

                    {graphResult.edges.map((edge, idx) => {
                      const src = graphResult.nodes.find((n) => n.id === edge.source)!;
                      const tgt = graphResult.nodes.find((n) => n.id === edge.target)!;
                      const isConnected =
                        edge.source === selectedGraphNode || edge.target === selectedGraphNode;
                      return (
                        <g key={idx}>
                          <line
                            x1={src.x + 56}
                            y1={src.y}
                            x2={tgt.x - 58}
                            y2={tgt.y}
                            stroke={isConnected ? '#B9382C' : '#CBD5E1'}
                            strokeWidth={isConnected ? Math.max(1.8, Math.abs(edge.weight) * 3.5) : 1.2}
                            markerEnd={isConnected ? 'url(#arrow-active)' : 'url(#arrow-muted)'}
                          />
                          {isConnected && (
                            <text
                              x={(src.x + tgt.x) / 2}
                              y={(src.y + tgt.y) / 2 - 5}
                              textAnchor="middle"
                              fontSize="10"
                              fontFamily="IBM Plex Mono"
                              fill="#B9382C"
                              fontWeight="600"
                            >
                              r={edge.weight.toFixed(2)}
                            </text>
                          )}
                        </g>
                      );
                    })}

                    {graphResult.nodes.map((node) => {
                      const isSel = node.id === selectedGraphNode;
                      const isOutcome = node.group === 'outcome';
                      return (
                        <g
                          key={node.id}
                          onClick={() => setSelectedGraphNode(node.id)}
                          className="cursor-pointer"
                        >
                          <rect
                            x={node.x - 56}
                            y={node.y - 22}
                            width="112"
                            height="44"
                            fill={isSel ? '#0F172A' : isOutcome ? '#FBF1F0' : '#FFFFFF'}
                            stroke={isSel ? '#0F172A' : isOutcome ? '#B9382C' : '#1E4E8C'}
                            strokeWidth={isSel ? '2' : '1.2'}
                          />
                          <text
                            x={node.x}
                            y={node.y + 4}
                            textAnchor="middle"
                            fontSize="11.5"
                            fontWeight="600"
                            fill={isSel ? '#FFFFFF' : '#0F172A'}
                          >
                            {node.label}
                          </text>
                        </g>
                      );
                    })}
                  </svg>
                </div>

                <div className="xl:col-span-4 bg-white border border-[#DDE3EC] p-6 space-y-4">
                  <h3 className="text-sm font-semibold text-[#0F172A]">
                    Selected Node Conditional Pathways
                  </h3>
                  <p className="text-xs text-[#64748B]">
                    Active variable:{' '}
                    <strong className="text-[#0F172A]">
                      {graphResult.nodes.find((n) => n.id === selectedGraphNode)?.label}
                    </strong>
                  </p>
                  <div className="divide-y divide-[#DDE3EC] border-t border-[#DDE3EC]">
                    {graphResult.edges
                      .filter(
                        (e) => e.source === selectedGraphNode || e.target === selectedGraphNode,
                      )
                      .map((e, i) => {
                        const s = graphResult.nodes.find((n) => n.id === e.source)?.label;
                        const t = graphResult.nodes.find((n) => n.id === e.target)?.label;
                        return (
                          <div key={i} className="py-2.5 flex items-center justify-between text-xs">
                            <span className="text-[#0F172A]">
                              {s} → {t}
                            </span>
                            <span className="font-mono tabular-nums text-[#B9382C]">
                              ρ={e.partialCorr.toFixed(2)}
                            </span>
                          </div>
                        );
                      })}
                  </div>
                </div>
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
