import { useState } from 'react';
import { AlertTriangle, CheckCircle2, RotateCcw } from 'lucide-react';
import { TECHNIQUE_TAXONOMY } from '../data/taxonomy';
import {
  CohortRecord,
  PatientProfile,
  PRESET_PATIENTS,
  PreprocessingConfig,
  SmokingStatus,
  STROKE_CLASSES,
  predictMultiClass,
  runMultitaskLearning,
  runOneClassAnalysis,
  runRegressionAnalysis,
  runStructuredOutput,
} from '../engine/strokeMiningEngine';

interface PatientPredictorProps {
  cohort: CohortRecord[];
  patient: PatientProfile;
  onChangePatient: (next: PatientProfile) => void;
  preprocessingConfig: PreprocessingConfig;
  onOpenAddPatient?: () => void;
}

const PERFUSION_IMAGE = '/src/assets/images/perfusion_contour_map_1795941399650.jpg';

export function PatientPredictor({
  cohort,
  patient,
  onChangePatient,
  preprocessingConfig,
  onOpenAddPatient,
}: PatientPredictorProps) {
  const [classifierId, setClassifierId] = useState<string>('weka-shogun');
  const [regressorId, setRegressorId] = useState<string>('shogun-torch3');
  const [oneClassId, setOneClassId] = useState<string>('pyml-sklearn');
  const [structuredId, setStructuredId] = useState<'nieme' | 'shogun'>('shogun');
  const [imgError, setImgError] = useState(false);

  const multiClassPairings = TECHNIQUE_TAXONOMY.find((t) => t.id === 'multi-class')!.pairings;
  const regressionPairings = TECHNIQUE_TAXONOMY.find((t) => t.id === 'regression')!.pairings;
  const oneClassPairings = TECHNIQUE_TAXONOMY.find((t) => t.id === 'one-class')!.pairings;

  const prepBoost = (preprocessingConfig.smote ? 0.08 : 0) + (preprocessingConfig.scaling === 'zscore' ? 0.04 : 0);
  const mcPred = predictMultiClass(patient, classifierId, prepBoost);
  const mtResult = runMultitaskLearning(patient, 0.55);
  const activeRegPairing = regressionPairings.find((p) => p.id === regressorId) ?? regressionPairings[0];
  const regResult = runRegressionAnalysis(cohort, patient, activeRegPairing.id, activeRegPairing.label);
  const ocResult = runOneClassAnalysis(cohort, patient, oneClassId, 0.08);
  const structResult = runStructuredOutput(patient, structuredId);

  const updateField = <K extends keyof PatientProfile>(key: K, value: PatientProfile[K]) => {
    onChangePatient({ ...patient, [key]: value });
  };

  const riskLevel =
    mtResult.acuteRiskProb >= 65
      ? { label: 'Critical Vascular Hazard', color: 'text-[#B9382C]' }
      : mtResult.acuteRiskProb >= 35
      ? { label: 'Elevated Clinical Risk', color: 'text-[#B46314]' }
      : { label: 'Low Baseline Risk', color: 'text-[#0F6E6E]' };

  return (
    <div className="space-y-8 pb-16">
      {/* Header & Quick Presets */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 border-b border-[#DDE3EC] pb-5">
        <div>
          <h1 className="font-serif text-3xl font-semibold text-[#0F172A]">
            Live Patient Stroke Prediction Console
          </h1>
          <p className="mt-1 text-sm text-[#475569]">
            Adjust hemodynamic and metabolic parameters to evaluate Multi-Class, Multitask, Regression, One-Class, and Structured Output models simultaneously.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {PRESET_PATIENTS.map((preset) => (
            <button
              key={preset.profile.id}
              type="button"
              onClick={() => onChangePatient({ ...preset.profile })}
              className={`px-3 py-1.5 text-xs font-medium border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                patient.id === preset.profile.id && patient.age === preset.profile.age
                  ? 'bg-[#0F172A] text-white border-[#0F172A]'
                  : 'bg-white text-[#475569] border-[#DDE3EC] hover:border-[#0F172A] hover:text-[#0F172A]'
              }`}
            >
              {preset.name}
            </button>
          ))}
        </div>
      </div>

      {/* Asymmetric Split Console */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-8 items-start">
        {/* Left Control Column */}
        <aside className="xl:col-span-4 bg-white border border-[#DDE3EC] divide-y divide-[#DDE3EC]">
          <div className="p-5 flex items-center justify-between gap-2">
            <div className="min-w-0">
              <h2 className="text-sm font-semibold text-[#0F172A]">Clinical Parameter Scrubbers</h2>
              <p className="text-xs text-[#64748B] mt-0.5 truncate">
                Patient ID: {patient.id}
                {patient.name ? ` · ${patient.name}` : ''}
              </p>
            </div>
            <div className="flex items-center gap-1.5 shrink-0">
              {onOpenAddPatient && (
                <button
                  type="button"
                  onClick={onOpenAddPatient}
                  className="px-2.5 py-1.5 text-xs font-medium text-[#1E4E8C] bg-[#EEF4FB] hover:bg-[#1E4E8C] hover:text-white transition-colors cursor-pointer whitespace-nowrap"
                >
                  New Intake
                </button>
              )}
              <button
                type="button"
                onClick={() => onChangePatient({ ...PRESET_PATIENTS[0].profile })}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs text-[#475569] hover:text-[#0F172A] border border-[#DDE3EC] cursor-pointer whitespace-nowrap"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>Reset</span>
              </button>
            </div>
          </div>

          {/* Continuous Biometric Sliders */}
          <div className="p-5 space-y-5">
            <div>
              <div className="flex justify-between text-xs mb-1.5">
                <label htmlFor="slider-age" className="font-medium text-[#0F172A]">Patient Age</label>
                <span className="font-mono tabular-nums text-[#0F172A] font-semibold">
                  {patient.age} <span className="text-[#64748B] font-normal">yrs</span>
                </span>
              </div>
              <input
                id="slider-age"
                type="range"
                min={24}
                max={90}
                value={patient.age}
                onChange={(e) => updateField('age', Number(e.target.value))}
                className="w-full"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1.5">
                <label htmlFor="slider-bp" className="font-medium text-[#0F172A]">Systolic Blood Pressure</label>
                <span className="font-mono tabular-nums text-[#0F172A] font-semibold">
                  {patient.systolicBP} <span className="text-[#64748B] font-normal">mmHg</span>
                </span>
              </div>
              <input
                id="slider-bp"
                type="range"
                min={95}
                max={220}
                value={patient.systolicBP}
                onChange={(e) => updateField('systolicBP', Number(e.target.value))}
                className="w-full"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1.5">
                <label htmlFor="slider-glu" className="font-medium text-[#0F172A]">Average Fasting Glucose</label>
                <span className="font-mono tabular-nums text-[#0F172A] font-semibold">
                  {patient.avgGlucose} <span className="text-[#64748B] font-normal">mg/dL</span>
                </span>
              </div>
              <input
                id="slider-glu"
                type="range"
                min={65}
                max={310}
                value={patient.avgGlucose}
                onChange={(e) => updateField('avgGlucose', Number(e.target.value))}
                className="w-full"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1.5">
                <label htmlFor="slider-bmi" className="font-medium text-[#0F172A]">Body Mass Index</label>
                <span className="font-mono tabular-nums text-[#0F172A] font-semibold">
                  {(patient.bmi ?? 27.5).toFixed(1)} <span className="text-[#64748B] font-normal">kg/m²</span>
                </span>
              </div>
              <input
                id="slider-bmi"
                type="range"
                min={17}
                max={46}
                step={0.1}
                value={patient.bmi ?? 27.5}
                onChange={(e) => updateField('bmi', Number(e.target.value))}
                className="w-full"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1.5">
                <label htmlFor="slider-ldl" className="font-medium text-[#0F172A]">LDL Cholesterol</label>
                <span className="font-mono tabular-nums text-[#0F172A] font-semibold">
                  {patient.ldlCholesterol} <span className="text-[#64748B] font-normal">mg/dL</span>
                </span>
              </div>
              <input
                id="slider-ldl"
                type="range"
                min={60}
                max={240}
                value={patient.ldlCholesterol}
                onChange={(e) => updateField('ldlCholesterol', Number(e.target.value))}
                className="w-full"
              />
            </div>
          </div>

          {/* Binary Clinical Comorbidities */}
          <div className="p-5 space-y-3">
            <p className="text-xs font-medium text-[#64748B]">Cardiovascular Comorbidities</p>
            <div className="grid grid-cols-2 gap-2.5">
              {(
                [
                  ['hypertension', 'Hypertension'],
                  ['heartDisease', 'Heart Disease'],
                  ['atrialFib', 'Atrial Fibrillation'],
                  ['priorTIA', 'Prior TIA Event'],
                ] as const
              ).map(([key, label]) => {
                const active = patient[key];
                return (
                  <button
                    key={key}
                    type="button"
                    onClick={() => updateField(key, !active)}
                    className={`px-3 py-2 text-xs font-medium text-left border transition-colors cursor-pointer ${
                      active
                        ? 'bg-[#EEF4FB] border-[#1E4E8C] text-[#1E4E8C]'
                        : 'bg-[#F6F7F9] border-[#DDE3EC] text-[#475569] hover:text-[#0F172A]'
                    }`}
                  >
                    {active ? 'Present · ' : 'Absent · '}
                    {label}
                  </button>
                );
              })}
            </div>

            <div className="pt-2">
              <p className="text-xs font-medium text-[#64748B] mb-2">Smoking History</p>
              <div className="grid grid-cols-3 gap-1 p-1 bg-[#EFF2F6]">
                {(['never', 'former', 'current'] as SmokingStatus[]).map((status) => (
                  <button
                    key={status}
                    type="button"
                    onClick={() => updateField('smoking', status)}
                    className={`py-1.5 text-xs font-medium capitalize transition-colors cursor-pointer whitespace-nowrap ${
                      patient.smoking === status
                        ? 'bg-white text-[#0F172A] shadow-xs'
                        : 'text-[#64748B] hover:text-[#0F172A]'
                    }`}
                  >
                    {status}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Active Inference Engine Selectors */}
          <div className="p-5 space-y-3.5 bg-[#F9FAFC]">
            <p className="text-xs font-medium text-[#0F172A]">Active Inference Backends</p>
            <div>
              <label htmlFor="sel-mc" className="block text-[11px] text-[#64748B] mb-1">
                Multi-Class Classifier
              </label>
              <select
                id="sel-mc"
                value={classifierId}
                onChange={(e) => setClassifierId(e.target.value)}
                className="w-full px-2.5 py-1.5 text-xs bg-white border border-[#DDE3EC] text-[#0F172A]"
              >
                {multiClassPairings.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.label} — {p.algorithm}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label htmlFor="sel-reg" className="block text-[11px] text-[#64748B] mb-1">
                Regression Estimator
              </label>
              <select
                id="sel-reg"
                value={regressorId}
                onChange={(e) => setRegressorId(e.target.value)}
                className="w-full px-2.5 py-1.5 text-xs bg-white border border-[#DDE3EC] text-[#0F172A]"
              >
                {regressionPairings.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.label}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label htmlFor="sel-oc" className="block text-[11px] text-[#64748B] mb-1">
                One-Class Novelty Detector
              </label>
              <select
                id="sel-oc"
                value={oneClassId}
                onChange={(e) => setOneClassId(e.target.value)}
                className="w-full px-2.5 py-1.5 text-xs bg-white border border-[#DDE3EC] text-[#0F172A]"
              >
                {oneClassPairings.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.label}
                  </option>
                ))}
              </select>
            </div>
          </div>
        </aside>

        {/* Right Main Diagnostic Stage */}
        <div className="xl:col-span-8 space-y-6">
          {/* Primary Classification + Perfusion Visual Split */}
          <div className="grid grid-cols-1 md:grid-cols-12 bg-white border border-[#DDE3EC] divide-y md:divide-y-0 md:divide-x divide-[#DDE3EC]">
            <div className="md:col-span-7 p-6 flex flex-col justify-between space-y-6">
              <div>
                <div className="flex items-center justify-between text-xs text-[#64748B]">
                  <span>Multi-Class Classification</span>
                  <span className="font-mono">{multiClassPairings.find((p) => p.id === classifierId)?.label}</span>
                </div>
                <div className="mt-3 flex items-baseline justify-between gap-4">
                  <h2 className="font-serif text-3xl font-semibold text-[#0F172A]">
                    {mcPred.predictedClass}
                  </h2>
                  <span className={`text-xs font-medium ${riskLevel.color}`}>{riskLevel.label}</span>
                </div>
                <p className="mt-1 text-xs text-[#64748B] font-mono tabular-nums">
                  Posterior confidence: {mcPred.confidence.toFixed(1)}% · Preprocessing:{' '}
                  {preprocessingConfig.scaling.toUpperCase()}
                  {preprocessingConfig.smote ? ' + SMOTE' : ''}
                </p>
              </div>

              <div className="space-y-3.5">
                {STROKE_CLASSES.map((cls) => {
                  const pct = mcPred.probabilities[cls];
                  const isTop = cls === mcPred.predictedClass;
                  const barColor =
                    cls === 'Hemorrhagic'
                      ? 'bg-[#B9382C]'
                      : cls === 'Ischemic'
                      ? 'bg-[#1E4E8C]'
                      : cls === 'TIA'
                      ? 'bg-[#B46314]'
                      : 'bg-[#0F6E6E]';
                  return (
                    <div key={cls}>
                      <div className="flex justify-between text-xs mb-1">
                        <span className={isTop ? 'font-semibold text-[#0F172A]' : 'text-[#475569]'}>
                          {cls}
                        </span>
                        <span className="font-mono tabular-nums font-medium text-[#0F172A]">
                          {pct.toFixed(1)}%
                        </span>
                      </div>
                      <div className="h-2 w-full bg-[#EFF2F6] overflow-hidden">
                        <div
                          className={`h-full transition-all duration-200 ${barColor}`}
                          style={{ width: `${Math.max(2, pct)}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Perfusion Contour Visual Anchor */}
            <div className="md:col-span-5 flex flex-col justify-between bg-[#F9FAFC]">
              <div className="relative flex-1 min-h-[210px] overflow-hidden bg-[#EEF2F6]">
                {!imgError ? (
                  <img
                    src={PERFUSION_IMAGE}
                    alt="Cerebral perfusion isoline contour topography"
                    referrerPolicy="no-referrer"
                    onError={() => setImgError(true)}
                    className="w-full h-full object-cover"
                  />
                ) : (
                  <div className="w-full h-full flex items-center justify-center p-6 text-xs text-[#64748B] atlas-grid-bg">
                    Cerebral Perfusion Contour Field
                  </div>
                )}
              </div>
              <div className="p-4 border-t border-[#DDE3EC] space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-[#64748B]">One-Class Status</span>
                  <span className="font-mono text-[#0F172A]">{oneClassPairings.find((p) => p.id === oneClassId)?.label}</span>
                </div>
                <div className="flex items-center gap-2 pt-0.5">
                  {ocResult.isAnomaly ? (
                    <AlertTriangle className="w-4 h-4 text-[#B9382C] shrink-0" />
                  ) : (
                    <CheckCircle2 className="w-4 h-4 text-[#0F6E6E] shrink-0" />
                  )}
                  <span
                    className={`text-xs font-semibold ${
                      ocResult.isAnomaly ? 'text-[#B9382C]' : 'text-[#0F6E6E]'
                    }`}
                  >
                    {ocResult.anomalyLabel}
                  </span>
                </div>
                <p className="text-[11px] font-mono tabular-nums text-[#64748B]">
                  Mahalanobis d = {ocResult.mahalanobisDistance.toFixed(2)} · Margin = {ocResult.patientScore >= 0 ? '+' : ''}
                  {ocResult.patientScore.toFixed(3)}
                </p>
              </div>
            </div>
          </div>

          {/* Multitask (Shogun) + Regression Outputs */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="bg-white border border-[#DDE3EC] p-6 space-y-4">
              <div className="flex items-center justify-between border-b border-[#DDE3EC] pb-3">
                <h3 className="font-serif text-lg font-semibold text-[#0F172A]">
                  Multitask Joint Prognosis
                </h3>
                <span className="text-xs font-mono text-[#1E4E8C]">Shogun</span>
              </div>
              <div className="grid grid-cols-3 gap-4 pt-1">
                <div>
                  <p className="text-[11px] text-[#64748B]">Acute Risk</p>
                  <p className="mt-1 font-mono tabular-nums text-2xl font-semibold text-[#0F172A]">
                    {mtResult.acuteRiskProb.toFixed(1)}
                    <span className="text-xs text-[#64748B] ml-0.5">%</span>
                  </p>
                </div>
                <div>
                  <p className="text-[11px] text-[#64748B]">90-Day mRS</p>
                  <p className="mt-1 font-mono tabular-nums text-2xl font-semibold text-[#0F172A]">
                    {mtResult.expectedMRS90.toFixed(1)}
                    <span className="text-xs text-[#64748B] ml-0.5">/6</span>
                  </p>
                </div>
                <div>
                  <p className="text-[11px] text-[#64748B]">1-Yr Recur</p>
                  <p className="mt-1 font-mono tabular-nums text-2xl font-semibold text-[#B9382C]">
                    {mtResult.recurrenceRisk1Yr.toFixed(1)}
                    <span className="text-xs text-[#64748B] ml-0.5">%</span>
                  </p>
                </div>
              </div>
              <p className="text-xs text-[#64748B] leading-relaxed">
                Joint L2,1 shared-subspace regularization couples acute onset, functional disability, and recurrence endpoints (MSE reduction: -19.0% vs single-task).
              </p>
            </div>

            <div className="bg-white border border-[#DDE3EC] p-6 space-y-4">
              <div className="flex items-center justify-between border-b border-[#DDE3EC] pb-3">
                <h3 className="font-serif text-lg font-semibold text-[#0F172A]">
                  Continuous Regression
                </h3>
                <span className="text-xs font-mono text-[#1E4E8C]">{activeRegPairing.label}</span>
              </div>
              <div className="grid grid-cols-3 gap-4 pt-1">
                <div>
                  <p className="text-[11px] text-[#64748B]">10-Yr Hazard</p>
                  <p className="mt-1 font-mono tabular-nums text-2xl font-semibold text-[#0F172A]">
                    {regResult.predictedTenYearRisk.toFixed(1)}
                    <span className="text-xs text-[#64748B] ml-0.5">%</span>
                  </p>
                </div>
                <div>
                  <p className="text-[11px] text-[#64748B]">Est. NIHSS</p>
                  <p className="mt-1 font-mono tabular-nums text-2xl font-semibold text-[#0F172A]">
                    {regResult.predictedNIHSS.toFixed(1)}
                    <span className="text-xs text-[#64748B] ml-0.5">pts</span>
                  </p>
                </div>
                <div>
                  <p className="text-[11px] text-[#64748B]">Acute Stay</p>
                  <p className="mt-1 font-mono tabular-nums text-2xl font-semibold text-[#0F172A]">
                    {regResult.predictedLOS.toFixed(1)}
                    <span className="text-xs text-[#64748B] ml-0.5">d</span>
                  </p>
                </div>
              </div>
              <p className="text-xs font-mono tabular-nums text-[#64748B]">
                Cohort fit: R² = {regResult.r2.toFixed(3)} · RMSE = {regResult.rmse.toFixed(2)} · MAE = {regResult.mae.toFixed(2)}
              </p>
            </div>
          </div>

          {/* Structured Output Sequence (Nieme / Shogun) */}
          <div className="bg-white border border-[#DDE3EC] p-6 space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-[#DDE3EC] pb-3.5">
              <div>
                <h3 className="font-serif text-lg font-semibold text-[#0F172A]">
                  Structured Output Care Trajectory (Viterbi Decoding)
                </h3>
                <p className="text-xs text-[#64748B] mt-0.5">
                  Optimal 5-stage clinical sequence · Joint Log-Likelihood: <span className="font-mono tabular-nums text-[#0F172A]">{structResult.jointLogLikelihood}</span>
                </p>
              </div>
              <div className="flex items-center gap-1 p-1 bg-[#EFF2F6] self-start sm:self-auto">
                {(['nieme', 'shogun'] as const).map((id) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setStructuredId(id)}
                    className={`px-3 py-1 text-xs font-medium capitalize cursor-pointer whitespace-nowrap ${
                      structuredId === id ? 'bg-white text-[#0F172A] shadow-xs' : 'text-[#64748B]'
                    }`}
                  >
                    {id === 'nieme' ? 'Nieme (CRF)' : 'Shogun (SO-SVM)'}
                  </button>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-5 gap-3">
              {structResult.stages.map((stage) => (
                <div key={stage.stageIndex} className="bg-[#F9FAFC] border border-[#DDE3EC] p-3.5 flex flex-col justify-between">
                  <div>
                    <span className="font-mono text-[11px] text-[#64748B]">
                      Stage 0{stage.stageIndex}
                    </span>
                    <p className="text-xs font-medium text-[#475569] mt-0.5">{stage.stageTitle}</p>
                    <p className="mt-2.5 text-sm font-semibold text-[#0F172A] leading-snug">
                      {stage.selectedState}
                    </p>
                  </div>
                  <p className="mt-3 pt-2 border-t border-[#DDE3EC] font-mono tabular-nums text-[11px] text-[#1E4E8C]">
                    P = {stage.transitionConfidence.toFixed(1)}%
                  </p>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
