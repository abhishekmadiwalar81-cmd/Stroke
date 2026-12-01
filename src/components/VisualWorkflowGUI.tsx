import { useState } from 'react';
import { Download, Play, Check } from 'lucide-react';
import {
  CohortRecord,
  PatientProfile,
  PreprocessingConfig,
  evaluateMultiClassCohort,
  predictMultiClass,
  runGraphicalModel,
  runPreprocessing,
  runTestFramework,
} from '../engine/strokeMiningEngine';

interface VisualWorkflowGUIProps {
  cohort: CohortRecord[];
  patient: PatientProfile;
  preprocessingConfig: PreprocessingConfig;
  onUpdatePreprocessing: (next: PreprocessingConfig) => void;
}

type GuiParadigm = 'weka-dlib' | 'nieme-orange' | 'pybrain-torch7';
type NodeId = 'source' | 'preprocess' | 'graph' | 'learner' | 'test' | 'triage';

interface PipelineNode {
  id: NodeId;
  step: string;
  title: string;
  x: number;
  y: number;
  adapter: string;
}

const GUI_PARADIGM_META: Record<
  GuiParadigm,
  {
    label: string;
    subtitle: string;
    adapters: Record<NodeId, string>;
  }
> = {
  'weka-dlib': {
    label: 'Weka & Dlib',
    subtitle: 'KnowledgeFlow Experiment Explorer & Kernel Inspector',
    adapters: {
      source: 'Weka ARFF / CSV Loader',
      preprocess: 'Weka SMOTE + Dlib Robust Scale',
      graph: 'Weka BayesNet Structure',
      learner: 'Weka & Shogun MKL Classifier',
      test: 'Dlib & Shogun 5-Fold CV',
      triage: 'Dlib One-Class + Subtype Output',
    },
  },
  'nieme-orange': {
    label: 'Nieme & Orange',
    subtitle: 'Visual Widget Canvas & Signal-Connected Workflow',
    adapters: {
      source: 'Orange Clinical Data Table',
      preprocess: 'Nieme & Shogun Normalization',
      graph: 'Orange Nomogram & Dependency DAG',
      learner: 'Nieme & Kernlab Discriminant',
      test: 'Weka & Nieme Paired Harness',
      triage: 'Nieme CRF Trajectory Decoder',
    },
  },
  'pybrain-torch7': {
    label: 'PyBrain & Torch 7',
    subtitle: 'Sequential Neural & Tensor Module Pipeline Studio',
    adapters: {
      source: 'Torch 7 Tensor Dataset Loader',
      preprocess: 'Orange & PyML L2 Conditioner',
      graph: 'PyBrain & PyML Factor Network',
      learner: 'PyBrain & Torch 3 Softmax MLP',
      test: 'Scikit-Learn Calibration Check',
      triage: 'Torch 7 Sequential Risk Head',
    },
  },
};

export function VisualWorkflowGUI({
  cohort,
  patient,
  preprocessingConfig,
  onUpdatePreprocessing,
}: VisualWorkflowGUIProps) {
  const [paradigm, setParadigm] = useState<GuiParadigm>('nieme-orange');
  const [selectedNode, setSelectedNode] = useState<NodeId>('learner');
  const [runCount, setRunCount] = useState(1);
  const [kFolds, setKFolds] = useState(5);

  const meta = GUI_PARADIGM_META[paradigm];

  const nodes: PipelineNode[] = [
    { id: 'source', step: '01', title: 'Clinical Cohort', x: 105, y: 120, adapter: meta.adapters.source },
    { id: 'preprocess', step: '02', title: 'Preprocessing', x: 285, y: 120, adapter: meta.adapters.preprocess },
    { id: 'graph', step: '03', title: 'Graphical Model', x: 465, y: 65, adapter: meta.adapters.graph },
    { id: 'learner', step: '04', title: 'Stroke Learner', x: 465, y: 175, adapter: meta.adapters.learner },
    { id: 'test', step: '05', title: 'Test Framework', x: 645, y: 120, adapter: meta.adapters.test },
    { id: 'triage', step: '06', title: 'Clinical Triage', x: 820, y: 120, adapter: meta.adapters.triage },
  ];

  const edges: Array<[NodeId, NodeId]> = [
    ['source', 'preprocess'],
    ['preprocess', 'graph'],
    ['preprocess', 'learner'],
    ['graph', 'test'],
    ['learner', 'test'],
    ['test', 'triage'],
  ];

  const learnerToolkit =
    paradigm === 'weka-dlib'
      ? 'weka-shogun'
      : paradigm === 'nieme-orange'
      ? 'nieme-kernlab'
      : 'pybrain-torch3';

  const prepResult = runPreprocessing(cohort, preprocessingConfig);
  const graphResult = runGraphicalModel(cohort, paradigm === 'nieme-orange' ? 'orange' : 'nieme-weka');
  const evalResult = evaluateMultiClassCohort(cohort, learnerToolkit, meta.label, preprocessingConfig);
  const testResults = runTestFramework(cohort, kFolds, preprocessingConfig);
  const livePred = predictMultiClass(patient, learnerToolkit, preprocessingConfig.smote ? 0.08 : 0);

  const handleExportCSV = () => {
    const headers = [
      'ID',
      'Age',
      'SystolicBP',
      'AvgGlucose',
      'ImputedBMI',
      'LDL',
      'Hypertension',
      'AtrialFib',
      'ActualClass',
      'TenYearRisk',
    ];
    const rows = prepResult.records.map((r) =>
      [
        r.id,
        r.age,
        r.systolicBP,
        r.avgGlucose,
        r.imputedBmi,
        r.ldlCholesterol,
        r.hypertension ? 1 : 0,
        r.atrialFib ? 1 : 0,
        r.actualClass,
        r.actualTenYearRisk,
      ].join(','),
    );
    const csv = [headers.join(','), ...rows].join('\n');
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `cerebromine_cohort_${paradigm}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-8 pb-16">
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 border-b border-[#DDE3EC] pb-5">
        <div>
          <h1 className="font-serif text-3xl font-semibold text-[#0F172A]">
            Graphical User Interface Pipeline Studio
          </h1>
          <p className="mt-1 text-sm text-[#475569]">
            Compose, inspect, and execute visual stroke data mining workflows modeled on Weka & Dlib, Nieme & Orange, and PyBrain & Torch 7.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={handleExportCSV}
            className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-[#0F172A] bg-white border border-[#DDE3EC] hover:border-[#0F172A] cursor-pointer whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            <span>Export Preprocessed CSV</span>
          </button>
          <button
            type="button"
            onClick={() => setRunCount((c) => c + 1)}
            className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-[#1E4E8C] hover:bg-[#173D6E] cursor-pointer whitespace-nowrap"
          >
            <Play className="w-3.5 h-3.5" />
            <span>Execute Workflow</span>
          </button>
        </div>
      </div>

      {/* GUI Paradigm Switcher */}
      <div className="grid grid-cols-1 md:grid-cols-3 bg-white border border-[#DDE3EC] divide-y md:divide-y-0 md:divide-x divide-[#DDE3EC]">
        {(['weka-dlib', 'nieme-orange', 'pybrain-torch7'] as GuiParadigm[]).map((key) => {
          const item = GUI_PARADIGM_META[key];
          const active = key === paradigm;
          return (
            <button
              key={key}
              type="button"
              onClick={() => setParadigm(key)}
              className={`p-5 text-left transition-colors cursor-pointer ${
                active ? 'bg-[#0F172A] text-white' : 'bg-white text-[#0F172A] hover:bg-[#F6F7F9]'
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="font-serif text-lg font-semibold">{item.label}</span>
                {active && <Check className="w-4 h-4 text-white" />}
              </div>
              <p className={`mt-1 text-xs ${active ? 'text-slate-300' : 'text-[#64748B]'}`}>
                {item.subtitle}
              </p>
            </button>
          );
        })}
      </div>

      {/* Interactive Node-Wire Canvas + Inspector */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-8 items-start">
        <div className="xl:col-span-8 bg-white border border-[#DDE3EC] p-6 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-[#0F172A]">
                {meta.label} Visual Signal Canvas
              </h2>
              <p className="text-xs text-[#64748B]">
                Click any pipeline widget to inspect parameters and stage outputs · Run #{runCount}
              </p>
            </div>
            <span className="font-mono text-xs tabular-nums text-[#0F6E6E]">
              Accuracy: {evalResult.accuracy.toFixed(1)}% · Macro F1: {evalResult.macroF1.toFixed(1)}%
            </span>
          </div>

          <div className="overflow-x-auto">
            <svg viewBox="0 0 925 245" className="w-full min-w-[720px] h-auto atlas-grid-bg border border-[#DDE3EC]">
              <defs>
                <marker
                  id="wire-arrow"
                  viewBox="0 0 10 10"
                  refX="8"
                  refY="5"
                  markerWidth="6"
                  markerHeight="6"
                  orient="auto"
                >
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="#1E4E8C" />
                </marker>
              </defs>

              {edges.map(([fromId, toId], i) => {
                const a = nodes.find((n) => n.id === fromId)!;
                const b = nodes.find((n) => n.id === toId)!;
                const x1 = a.x + 76;
                const y1 = a.y;
                const x2 = b.x - 78;
                const y2 = b.y;
                const midX = (x1 + x2) / 2;
                const pathD = `M ${x1} ${y1} C ${midX} ${y1}, ${midX} ${y2}, ${x2} ${y2}`;
                return (
                  <path
                    key={i}
                    d={pathD}
                    fill="none"
                    stroke="#1E4E8C"
                    strokeWidth="1.6"
                    markerEnd="url(#wire-arrow)"
                  />
                );
              })}

              {nodes.map((node) => {
                const isSelected = node.id === selectedNode;
                return (
                  <g
                    key={node.id}
                    onClick={() => setSelectedNode(node.id)}
                    className="cursor-pointer"
                  >
                    <rect
                      x={node.x - 76}
                      y={node.y - 34}
                      width="152"
                      height="68"
                      fill={isSelected ? '#0F172A' : '#FFFFFF'}
                      stroke={isSelected ? '#0F172A' : '#1E4E8C'}
                      strokeWidth={isSelected ? '2' : '1.2'}
                    />
                    <text
                      x={node.x - 64}
                      y={node.y - 14}
                      fontSize="10"
                      fontFamily="IBM Plex Mono"
                      fill={isSelected ? '#94A3B8' : '#64748B'}
                    >
                      NODE {node.step}
                    </text>
                    <text
                      x={node.x - 64}
                      y={node.y + 4}
                      fontSize="12.5"
                      fontWeight="600"
                      fill={isSelected ? '#FFFFFF' : '#0F172A'}
                    >
                      {node.title}
                    </text>
                    <text
                      x={node.x - 64}
                      y={node.y + 21}
                      fontSize="9.5"
                      fill={isSelected ? '#CBD5E1' : '#1E4E8C'}
                    >
                      {node.adapter.length > 23 ? `${node.adapter.slice(0, 22)}…` : node.adapter}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>
        </div>

        {/* Right Node Inspector */}
        <aside className="xl:col-span-4 bg-white border border-[#DDE3EC] p-6 space-y-5">
          <div className="border-b border-[#DDE3EC] pb-3.5">
            <p className="font-mono text-xs text-[#1E4E8C]">
              Widget Inspector · {nodes.find((n) => n.id === selectedNode)?.step}
            </p>
            <h3 className="font-serif text-xl font-semibold text-[#0F172A] mt-1">
              {nodes.find((n) => n.id === selectedNode)?.title}
            </h3>
            <p className="text-xs text-[#64748B] mt-0.5">
              {nodes.find((n) => n.id === selectedNode)?.adapter}
            </p>
          </div>

          {selectedNode === 'source' && (
            <div className="space-y-3 text-xs">
              <div className="flex justify-between py-1.5 border-b border-[#DDE3EC]">
                <span className="text-[#64748B]">Total Patient Records</span>
                <span className="font-mono tabular-nums font-semibold">{cohort.length}</span>
              </div>
              <div className="flex justify-between py-1.5 border-b border-[#DDE3EC]">
                <span className="text-[#64748B]">Feature Dimensionality</span>
                <span className="font-mono tabular-nums">10 clinical covariates</span>
              </div>
              <div className="flex justify-between py-1.5 border-b border-[#DDE3EC]">
                <span className="text-[#64748B]">Unlabeled Pool (Semi-Sup)</span>
                <span className="font-mono tabular-nums">
                  {cohort.filter((c) => !c.isLabeled).length} records
                </span>
              </div>
              <div className="flex justify-between py-1.5">
                <span className="text-[#64748B]">Cryptogenic Outliers</span>
                <span className="font-mono tabular-nums text-[#B9382C]">
                  {cohort.filter((c) => c.isCryptogenicOutlier).length} flagged
                </span>
              </div>
            </div>
          )}

          {selectedNode === 'preprocess' && (
            <div className="space-y-4 text-xs">
              <div>
                <label className="block font-medium text-[#0F172A] mb-1">Scaling Transform</label>
                <select
                  value={preprocessingConfig.scaling}
                  onChange={(e) =>
                    onUpdatePreprocessing({
                      ...preprocessingConfig,
                      scaling: e.target.value as 'zscore' | 'minmax' | 'robust',
                    })
                  }
                  className="w-full px-3 py-2 bg-[#F6F7F9] border border-[#DDE3EC]"
                >
                  <option value="zscore">Z-Score Standardization</option>
                  <option value="minmax">Min-Max [0, 1]</option>
                  <option value="robust">Robust IQR Scaling</option>
                </select>
              </div>
              <button
                type="button"
                onClick={() =>
                  onUpdatePreprocessing({
                    ...preprocessingConfig,
                    smote: !preprocessingConfig.smote,
                  })
                }
                className="w-full px-3 py-2 border border-[#1E4E8C] text-[#1E4E8C] bg-[#EEF4FB] font-medium cursor-pointer"
              >
                SMOTE Oversampling: {preprocessingConfig.smote ? 'Active' : 'Inactive'}
              </button>
              <p className="text-[#64748B] font-mono tabular-nums">
                Imputed BMI: {prepResult.imputedCount} · Synthetic rows: +{prepResult.syntheticSmoteCount}
              </p>
            </div>
          )}

          {selectedNode === 'graph' && (
            <div className="space-y-3 text-xs">
              <div className="flex justify-between py-1.5 border-b border-[#DDE3EC]">
                <span className="text-[#64748B]">Directed Edges</span>
                <span className="font-mono tabular-nums font-semibold">{graphResult.edges.length}</span>
              </div>
              <div className="flex justify-between py-1.5 border-b border-[#DDE3EC]">
                <span className="text-[#64748B]">Network Log-Likelihood</span>
                <span className="font-mono tabular-nums">{graphResult.logLikelihood}</span>
              </div>
              <div className="flex justify-between py-1.5">
                <span className="text-[#64748B]">BIC Structure Score</span>
                <span className="font-mono tabular-nums text-[#1E4E8C]">{graphResult.bicScore}</span>
              </div>
            </div>
          )}

          {selectedNode === 'learner' && (
            <div className="space-y-3 text-xs">
              <div className="flex justify-between py-1.5 border-b border-[#DDE3EC]">
                <span className="text-[#64748B]">Cohort Accuracy</span>
                <span className="font-mono tabular-nums font-semibold text-[#0F172A]">
                  {evalResult.accuracy.toFixed(1)}%
                </span>
              </div>
              <div className="flex justify-between py-1.5 border-b border-[#DDE3EC]">
                <span className="text-[#64748B]">Macro F1</span>
                <span className="font-mono tabular-nums text-[#1E4E8C] font-semibold">
                  {evalResult.macroF1.toFixed(1)}%
                </span>
              </div>
              <div className="flex justify-between py-1.5">
                <span className="text-[#64748B]">Weighted Precision</span>
                <span className="font-mono tabular-nums">{evalResult.weightedPrecision.toFixed(1)}%</span>
              </div>
            </div>
          )}

          {selectedNode === 'test' && (
            <div className="space-y-4 text-xs">
              <div>
                <label className="block font-medium text-[#0F172A] mb-1.5">
                  Stratified Cross-Validation Folds (K)
                </label>
                <div className="grid grid-cols-3 gap-1.5">
                  {[3, 5, 10].map((k) => (
                    <button
                      key={k}
                      type="button"
                      onClick={() => setKFolds(k)}
                      className={`py-1.5 border font-mono cursor-pointer ${
                        kFolds === k
                          ? 'bg-[#0F172A] text-white border-[#0F172A]'
                          : 'bg-[#F6F7F9] text-[#475569] border-[#DDE3EC]'
                      }`}
                    >
                      {k}-Fold
                    </button>
                  ))}
                </div>
              </div>
              <div className="divide-y divide-[#DDE3EC] border-t border-[#DDE3EC]">
                {testResults.map((t) => (
                  <div key={t.toolkitId} className="py-2 flex justify-between">
                    <span className="text-[#475569]">{t.label}</span>
                    <span className="font-mono tabular-nums font-semibold text-[#0F172A]">
                      AUC {t.auc.toFixed(3)}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {selectedNode === 'triage' && (
            <div className="space-y-3 text-xs">
              <p className="text-[#64748B]">
                Live Pipeline Prediction for Patient <strong className="text-[#0F172A]">{patient.id}</strong>:
              </p>
              <p className="font-serif text-2xl font-semibold text-[#B9382C]">{livePred.predictedClass}</p>
              <p className="font-mono tabular-nums text-[#0F172A]">
                Confidence: {livePred.confidence.toFixed(1)}%
              </p>
            </div>
          )}
        </aside>
      </div>
    </div>
  );
}
