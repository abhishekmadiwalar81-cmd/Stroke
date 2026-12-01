import { FormEvent, useMemo, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Play,
  RotateCcw,
  Trash2,
  UserPlus,
} from 'lucide-react';
import { TECHNIQUE_TAXONOMY } from '../data/taxonomy';
import {
  CohortRecord,
  PatientProfile,
  PreprocessingConfig,
  SmokingStatus,
  STROKE_CLASSES,
  predictMultiClass,
  runMultitaskLearning,
  runOneClassAnalysis,
  runRegressionAnalysis,
  runStructuredOutput,
} from '../engine/strokeMiningEngine';

interface AddPatientIntakeProps {
  cohort: CohortRecord[];
  preprocessingConfig: PreprocessingConfig;
  onAddAndSavePatient: (profile: PatientProfile, saveToCohort: boolean) => void;
  onOpenInPredictor: (profile: PatientProfile) => void;
  onRemoveCustomPatient: (id: string) => void;
  onOpenRegistry: () => void;
}

interface FormState {
  id: string;
  name: string;
  notes: string;
  age: string;
  systolicBP: string;
  avgGlucose: string;
  bmi: string;
  bmiMissing: boolean;
  ldlCholesterol: string;
  hypertension: boolean;
  heartDisease: boolean;
  atrialFib: boolean;
  priorTIA: boolean;
  smoking: SmokingStatus;
  saveToCohort: boolean;
}

function getNextPatientId(cohort: CohortRecord[]): string {
  const numericIds = cohort
    .map((c) => {
      const match = c.id.match(/(\d+)$/);
      return match ? Number(match[1]) : 0;
    })
    .filter((n) => !Number.isNaN(n));
  const maxId = numericIds.length > 0 ? Math.max(...numericIds) : 1240;
  return `PT-${maxId + 1}`;
}

function createInitialForm(nextId: string): FormState {
  return {
    id: nextId,
    name: '',
    notes: '',
    age: '64',
    systolicBP: '156',
    avgGlucose: '148',
    bmi: '29.2',
    bmiMissing: false,
    ldlCholesterol: '145',
    hypertension: true,
    heartDisease: false,
    atrialFib: false,
    priorTIA: false,
    smoking: 'former',
    saveToCohort: true,
  };
}

export function AddPatientIntake({
  cohort,
  preprocessingConfig,
  onAddAndSavePatient,
  onOpenInPredictor,
  onRemoveCustomPatient,
  onOpenRegistry,
}: AddPatientIntakeProps) {
  const [form, setForm] = useState<FormState>(() => createInitialForm(getNextPatientId(cohort)));
  const [classifierId, setClassifierId] = useState<string>('weka-shogun');
  const [regressorId, setRegressorId] = useState<string>('shogun-torch3');
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [lastSubmitted, setLastSubmitted] = useState<{
    profile: PatientProfile;
    savedToCohort: boolean;
    timestamp: string;
  } | null>(null);

  const multiClassPairings = TECHNIQUE_TAXONOMY.find((t) => t.id === 'multi-class')!.pairings;
  const regressionPairings = TECHNIQUE_TAXONOMY.find((t) => t.id === 'regression')!.pairings;

  const customPatients = useMemo(() => cohort.filter((c) => c.isCustom), [cohort]);

  const validateAndBuildProfile = (): PatientProfile | null => {
    const trimmedId = form.id.trim();
    if (!trimmedId) {
      setErrorMessage('Please enter a Patient ID.');
      return null;
    }

    const age = Number(form.age);
    const systolicBP = Number(form.systolicBP);
    const avgGlucose = Number(form.avgGlucose);
    const ldlCholesterol = Number(form.ldlCholesterol);
    const bmi = form.bmiMissing ? null : Number(form.bmi);

    if (Number.isNaN(age) || age < 18 || age > 105) {
      setErrorMessage('Age must be between 18 and 105 years.');
      return null;
    }
    if (Number.isNaN(systolicBP) || systolicBP < 70 || systolicBP > 260) {
      setErrorMessage('Systolic Blood Pressure must be between 70 and 260 mmHg.');
      return null;
    }
    if (Number.isNaN(avgGlucose) || avgGlucose < 45 || avgGlucose > 450) {
      setErrorMessage('Fasting Glucose must be between 45 and 450 mg/dL.');
      return null;
    }
    if (!form.bmiMissing && (bmi === null || Number.isNaN(bmi) || bmi < 12 || bmi > 65)) {
      setErrorMessage('BMI must be between 12.0 and 65.0 kg/m², or check "BMI Unknown".');
      return null;
    }
    if (Number.isNaN(ldlCholesterol) || ldlCholesterol < 30 || ldlCholesterol > 350) {
      setErrorMessage('LDL Cholesterol must be between 30 and 350 mg/dL.');
      return null;
    }

    setErrorMessage(null);
    return {
      id: trimmedId,
      name: form.name.trim() || undefined,
      notes: form.notes.trim() || undefined,
      age: Math.round(age),
      systolicBP: Math.round(systolicBP),
      avgGlucose: Math.round(avgGlucose),
      bmi: bmi !== null ? Number(bmi.toFixed(1)) : null,
      ldlCholesterol: Math.round(ldlCholesterol),
      hypertension: form.hypertension,
      heartDisease: form.heartDisease,
      atrialFib: form.atrialFib,
      priorTIA: form.priorTIA,
      smoking: form.smoking,
    };
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    const profile = validateAndBuildProfile();
    if (!profile) return;

    onAddAndSavePatient(profile, form.saveToCohort);
    setLastSubmitted({
      profile,
      savedToCohort: form.saveToCohort,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
    });

    if (form.saveToCohort) {
      // Advance ID automatically for next patient intake
      const nextNumMatch = profile.id.match(/(\d+)$/);
      if (nextNumMatch) {
        const prefix = profile.id.slice(0, profile.id.length - nextNumMatch[1].length);
        const nextNum = Number(nextNumMatch[1]) + 1;
        setForm((prev) => ({ ...prev, id: `${prefix}${nextNum}` }));
      }
    }
  };

  const handleFillSample = () => {
    setErrorMessage(null);
    setForm((prev) => ({
      ...prev,
      name: 'Margaret Lin',
      notes: 'Presented with transient left-sided weakness and elevated morning BP.',
      age: '71',
      systolicBP: '184',
      avgGlucose: '198',
      bmi: '31.6',
      bmiMissing: false,
      ldlCholesterol: '174',
      hypertension: true,
      heartDisease: true,
      atrialFib: true,
      priorTIA: true,
      smoking: 'former',
    }));
  };

  const handleClear = () => {
    setErrorMessage(null);
    setForm(createInitialForm(getNextPatientId(cohort)));
  };

  const analysisOutput = useMemo(() => {
    if (!lastSubmitted) return null;
    const p = lastSubmitted.profile;
    const prepBoost =
      (preprocessingConfig.smote ? 0.08 : 0) + (preprocessingConfig.scaling === 'zscore' ? 0.04 : 0);
    const mc = predictMultiClass(p, classifierId, prepBoost);
    const regPairing = regressionPairings.find((r) => r.id === regressorId) ?? regressionPairings[0];
    const reg = runRegressionAnalysis(cohort, p, regPairing.id, regPairing.label);
    const mt = runMultitaskLearning(p, 0.55);
    const oc = runOneClassAnalysis(cohort, p, 'pyml-sklearn', 0.08);
    const struct = runStructuredOutput(p, 'shogun');
    return { mc, reg, mt, oc, struct };
  }, [lastSubmitted, cohort, classifierId, regressorId, preprocessingConfig, regressionPairings]);

  const riskSummary = useMemo(() => {
    if (!analysisOutput) return null;
    const acute = analysisOutput.mt.acuteRiskProb;
    if (acute >= 65) return { label: 'Critical Vascular Hazard', color: 'text-[#B9382C]' };
    if (acute >= 35) return { label: 'Elevated Clinical Risk', color: 'text-[#B46314]' };
    return { label: 'Low Baseline Risk', color: 'text-[#0F6E6E]' };
  }, [analysisOutput]);

  return (
    <div className="space-y-10 pb-16">
      {/* Page Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 border-b border-[#DDE3EC] pb-5">
        <div>
          <p className="text-xs font-medium tracking-wider text-[#1E4E8C]">
            Clinical Patient Intake & Instant Inference
          </p>
          <h1 className="mt-1 font-serif text-3xl font-semibold text-[#0F172A]">
            Add Patient Details & Run Analysis
          </h1>
          <p className="mt-1 text-sm text-[#475569] max-w-2xl">
            Enter exact clinical measurements, comorbidities, and patient identifiers to execute the full stroke prediction suite and optionally register the record in the cohort.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={handleFillSample}
            className="px-3.5 py-2 text-xs font-medium text-[#0F172A] bg-white border border-[#DDE3EC] hover:border-[#0F172A] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Fill Sample Case
          </button>
          <button
            type="button"
            onClick={handleClear}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-[#475569] bg-white border border-[#DDE3EC] hover:text-[#0F172A] hover:border-[#0F172A] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            <span>Reset Form</span>
          </button>
        </div>
      </div>

      {/* Main 2-Column Split: Intake Form + Instant Diagnostic Report */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-8 items-start">
        {/* Left: Structured Patient Intake Form */}
        <form
          onSubmit={handleSubmit}
          className="xl:col-span-7 bg-white border border-[#DDE3EC] divide-y divide-[#DDE3EC]"
        >
          {/* Section 1: Identity */}
          <div className="p-6 space-y-4">
            <div className="flex items-baseline justify-between gap-4">
              <h2 className="font-serif text-lg font-semibold text-[#0F172A]">
                01. Patient Identification
              </h2>
              <span className="text-xs text-[#64748B]">Required: ID</span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <label htmlFor="intake-id" className="block text-xs font-medium text-[#0F172A] mb-1.5">
                  Patient ID
                </label>
                <input
                  id="intake-id"
                  type="text"
                  required
                  value={form.id}
                  onChange={(e) => setForm({ ...form, id: e.target.value })}
                  placeholder="PT-1241"
                  className="w-full px-3 py-2 text-sm font-mono bg-[#F6F7F9] border border-[#DDE3EC] text-[#0F172A] focus:outline-none focus:bg-white focus:border-[#1E4E8C]"
                />
              </div>

              <div>
                <label htmlFor="intake-name" className="block text-xs font-medium text-[#0F172A] mb-1.5">
                  Patient Full Name <span className="text-[#64748B] font-normal">(optional)</span>
                </label>
                <input
                  id="intake-name"
                  type="text"
                  value={form.name}
                  onChange={(e) => setForm({ ...form, name: e.target.value })}
                  placeholder="e.g. Elena Rostova"
                  className="w-full px-3 py-2 text-sm bg-[#F6F7F9] border border-[#DDE3EC] text-[#0F172A] focus:outline-none focus:bg-white focus:border-[#1E4E8C]"
                />
              </div>
            </div>

            <div>
              <label htmlFor="intake-notes" className="block text-xs font-medium text-[#0F172A] mb-1.5">
                Clinical Intake Notes <span className="text-[#64748B] font-normal">(optional)</span>
              </label>
              <input
                id="intake-notes"
                type="text"
                value={form.notes}
                onChange={(e) => setForm({ ...form, notes: e.target.value })}
                placeholder="Presenting symptoms, triage observations, or medication context"
                className="w-full px-3 py-2 text-sm bg-[#F6F7F9] border border-[#DDE3EC] text-[#0F172A] focus:outline-none focus:bg-white focus:border-[#1E4E8C]"
              />
            </div>
          </div>

          {/* Section 2: Quantitative Vitals & Lab Panel */}
          <div className="p-6 space-y-4">
            <div className="flex items-baseline justify-between gap-4">
              <h2 className="font-serif text-lg font-semibold text-[#0F172A]">
                02. Hemodynamic & Metabolic Measurements
              </h2>
              <span className="text-xs font-mono text-[#64748B]">Numeric Vitals</span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
              <div>
                <label htmlFor="intake-age" className="flex justify-between text-xs font-medium text-[#0F172A] mb-1.5">
                  <span>Age</span>
                  <span className="font-mono text-[#64748B] font-normal">yrs (18–105)</span>
                </label>
                <input
                  id="intake-age"
                  type="number"
                  min={18}
                  max={105}
                  required
                  value={form.age}
                  onChange={(e) => setForm({ ...form, age: e.target.value })}
                  className="w-full px-3 py-2 text-sm font-mono tabular-nums bg-[#F6F7F9] border border-[#DDE3EC] text-[#0F172A] focus:outline-none focus:bg-white focus:border-[#1E4E8C]"
                />
              </div>

              <div>
                <label htmlFor="intake-bp" className="flex justify-between text-xs font-medium text-[#0F172A] mb-1.5">
                  <span>Systolic BP</span>
                  <span className="font-mono text-[#64748B] font-normal">mmHg</span>
                </label>
                <input
                  id="intake-bp"
                  type="number"
                  min={70}
                  max={260}
                  required
                  value={form.systolicBP}
                  onChange={(e) => setForm({ ...form, systolicBP: e.target.value })}
                  className="w-full px-3 py-2 text-sm font-mono tabular-nums bg-[#F6F7F9] border border-[#DDE3EC] text-[#0F172A] focus:outline-none focus:bg-white focus:border-[#1E4E8C]"
                />
              </div>

              <div>
                <label htmlFor="intake-glu" className="flex justify-between text-xs font-medium text-[#0F172A] mb-1.5">
                  <span>Fasting Glucose</span>
                  <span className="font-mono text-[#64748B] font-normal">mg/dL</span>
                </label>
                <input
                  id="intake-glu"
                  type="number"
                  min={45}
                  max={450}
                  required
                  value={form.avgGlucose}
                  onChange={(e) => setForm({ ...form, avgGlucose: e.target.value })}
                  className="w-full px-3 py-2 text-sm font-mono tabular-nums bg-[#F6F7F9] border border-[#DDE3EC] text-[#0F172A] focus:outline-none focus:bg-white focus:border-[#1E4E8C]"
                />
              </div>

              <div>
                <label htmlFor="intake-ldl" className="flex justify-between text-xs font-medium text-[#0F172A] mb-1.5">
                  <span>LDL Cholesterol</span>
                  <span className="font-mono text-[#64748B] font-normal">mg/dL</span>
                </label>
                <input
                  id="intake-ldl"
                  type="number"
                  min={30}
                  max={350}
                  required
                  value={form.ldlCholesterol}
                  onChange={(e) => setForm({ ...form, ldlCholesterol: e.target.value })}
                  className="w-full px-3 py-2 text-sm font-mono tabular-nums bg-[#F6F7F9] border border-[#DDE3EC] text-[#0F172A] focus:outline-none focus:bg-white focus:border-[#1E4E8C]"
                />
              </div>

              <div className="sm:col-span-2">
                <div className="flex items-center justify-between text-xs mb-1.5">
                  <label htmlFor="intake-bmi" className="font-medium text-[#0F172A]">
                    Body Mass Index <span className="font-mono text-[#64748B] font-normal">(kg/m²)</span>
                  </label>
                  <label className="inline-flex items-center gap-1.5 text-[#475569] cursor-pointer">
                    <input
                      type="checkbox"
                      checked={form.bmiMissing}
                      onChange={(e) => setForm({ ...form, bmiMissing: e.target.checked })}
                      className="accent-[#1E4E8C]"
                    />
                    <span>BMI Unknown (impute automatically)</span>
                  </label>
                </div>
                <input
                  id="intake-bmi"
                  type="number"
                  step="0.1"
                  min={12}
                  max={65}
                  disabled={form.bmiMissing}
                  required={!form.bmiMissing}
                  value={form.bmiMissing ? '' : form.bmi}
                  placeholder={form.bmiMissing ? 'Will be imputed via active Preprocessing pipeline' : '27.5'}
                  onChange={(e) => setForm({ ...form, bmi: e.target.value })}
                  className="w-full px-3 py-2 text-sm font-mono tabular-nums bg-[#F6F7F9] border border-[#DDE3EC] text-[#0F172A] disabled:opacity-55 focus:outline-none focus:bg-white focus:border-[#1E4E8C]"
                />
              </div>
            </div>
          </div>

          {/* Section 3: Comorbidities & Smoking */}
          <div className="p-6 space-y-5">
            <h2 className="font-serif text-lg font-semibold text-[#0F172A]">
              03. Cardiovascular Risk Factors
            </h2>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {(
                [
                  ['hypertension', 'Hypertension', 'Diagnosed chronic elevated arterial pressure'],
                  ['heartDisease', 'Heart Disease', 'Coronary artery disease or structural pathology'],
                  ['atrialFib', 'Atrial Fibrillation', 'Irregular atrial rhythm raising embolic hazard'],
                  ['priorTIA', 'Prior TIA Event', 'History of transient ischemic neurological deficit'],
                ] as const
              ).map(([key, label, desc]) => {
                const active = form[key];
                return (
                  <button
                    key={key}
                    type="button"
                    onClick={() => setForm({ ...form, [key]: !active })}
                    className={`p-3.5 text-left border transition-colors cursor-pointer ${
                      active
                        ? 'bg-[#EEF4FB] border-[#1E4E8C]'
                        : 'bg-[#F6F7F9] border-[#DDE3EC] hover:border-[#0F172A]'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className={`text-xs font-semibold ${active ? 'text-[#1E4E8C]' : 'text-[#0F172A]'}`}>
                        {label}
                      </span>
                      <span
                        className={`text-[11px] font-mono ${
                          active ? 'text-[#1E4E8C] font-semibold' : 'text-[#64748B]'
                        }`}
                      >
                        {active ? 'Present' : 'Absent'}
                      </span>
                    </div>
                    <p className="mt-1 text-[11px] text-[#64748B] leading-snug">{desc}</p>
                  </button>
                );
              })}
            </div>

            <div>
              <p className="text-xs font-medium text-[#0F172A] mb-2">Smoking History</p>
              <div className="grid grid-cols-3 gap-1.5 p-1 bg-[#EFF2F6]">
                {(['never', 'former', 'current'] as SmokingStatus[]).map((status) => (
                  <button
                    key={status}
                    type="button"
                    onClick={() => setForm({ ...form, smoking: status })}
                    className={`py-2 text-xs font-medium capitalize transition-colors cursor-pointer whitespace-nowrap ${
                      form.smoking === status
                        ? 'bg-white text-[#0F172A] shadow-xs'
                        : 'text-[#64748B] hover:text-[#0F172A]'
                    }`}
                  >
                    {status === 'never' ? 'Never Smoked' : status === 'former' ? 'Former Smoker' : 'Current Smoker'}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Section 4: Engine Configuration & Run CTA */}
          <div className="p-6 space-y-5 bg-[#F9FAFC]">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <label htmlFor="intake-mc" className="block text-xs font-medium text-[#0F172A] mb-1.5">
                  Multi-Class Classifier
                </label>
                <select
                  id="intake-mc"
                  value={classifierId}
                  onChange={(e) => setClassifierId(e.target.value)}
                  className="w-full px-3 py-2 text-xs bg-white border border-[#DDE3EC] text-[#0F172A]"
                >
                  {multiClassPairings.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.label} — {p.algorithm}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label htmlFor="intake-reg" className="block text-xs font-medium text-[#0F172A] mb-1.5">
                  Regression Estimator
                </label>
                <select
                  id="intake-reg"
                  value={regressorId}
                  onChange={(e) => setRegressorId(e.target.value)}
                  className="w-full px-3 py-2 text-xs bg-white border border-[#DDE3EC] text-[#0F172A]"
                >
                  {regressionPairings.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.label}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <label className="flex items-center gap-2.5 text-xs text-[#0F172A] cursor-pointer">
              <input
                type="checkbox"
                checked={form.saveToCohort}
                onChange={(e) => setForm({ ...form, saveToCohort: e.target.checked })}
                className="accent-[#1E4E8C] w-4 h-4"
              />
              <span>
                Save patient record into the <strong>Clinical Cohort Registry</strong> (updates Benchmarks &amp; Techniques Lab)
              </span>
            </label>

            {errorMessage && (
              <div className="p-3 bg-[#FBF1F0] border border-[#B9382C]/40 text-xs text-[#B9382C] flex items-center gap-2">
                <AlertTriangle className="w-4 h-4 shrink-0" />
                <span>{errorMessage}</span>
              </div>
            )}

            <div className="flex flex-wrap items-center gap-3 pt-1">
              <button
                type="submit"
                className="inline-flex items-center gap-2 px-5 py-2.5 text-sm font-medium text-white bg-[#1E4E8C] hover:bg-[#173D6E] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Play className="w-4 h-4" />
                <span>Run Stroke Analysis</span>
              </button>

              <button
                type="button"
                onClick={() => {
                  const profile = validateAndBuildProfile();
                  if (!profile) return;
                  onAddAndSavePatient(profile, form.saveToCohort);
                  onOpenInPredictor(profile);
                }}
                className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-medium text-[#0F172A] bg-white border border-[#DDE3EC] hover:border-[#0F172A] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <span>Save &amp; Open Full Predictor</span>
                <ArrowRight className="w-4 h-4" />
              </button>
            </div>
          </div>
        </form>

        {/* Right: Instant Analysis Result Panel */}
        <aside className="xl:col-span-5 bg-white border border-[#DDE3EC] divide-y divide-[#DDE3EC]">
          {!lastSubmitted || !analysisOutput || !riskSummary ? (
            <div className="p-8 space-y-6">
              <div className="space-y-2">
                <p className="text-xs font-mono text-[#64748B]">Awaiting Execution</p>
                <h2 className="font-serif text-2xl font-semibold text-[#0F172A]">
                  Ready to Evaluate Patient
                </h2>
                <p className="text-sm text-[#475569] leading-relaxed">
                  Fill in the patient’s hemodynamic measurements and comorbidities on the left, then click <strong>Run Stroke Analysis</strong> to generate multi-class subtype probabilities, anomaly detection, prognosis scores, and a 5-stage care pathway.
                </p>
              </div>

              <div className="border-t border-[#DDE3EC] pt-5 space-y-2.5 text-xs">
                <p className="font-medium text-[#0F172A]">Models executed on run:</p>
                <ul className="space-y-1.5 text-[#475569]">
                  <li>01. Multi-Class Subtype Classification (4 stroke outcomes)</li>
                  <li>02. One-Class Anomaly Detection (cryptogenic outlier check)</li>
                  <li>03. Shogun Multitask Prognosis (Acute, 90-Day mRS, 1-Yr Recurrence)</li>
                  <li>04. Continuous Regression (10-Yr Hazard, NIHSS, Acute Stay)</li>
                  <li>05. Structured Output Care Trajectory (5-stage Viterbi path)</li>
                </ul>
              </div>
            </div>
          ) : (
            <>
              {/* Result Top Banner */}
              <div className="p-6 space-y-4">
                <div className="flex items-center justify-between text-xs text-[#64748B]">
                  <span className="font-mono text-[#0F172A] font-medium">
                    {lastSubmitted.profile.id}
                    {lastSubmitted.profile.name ? ` · ${lastSubmitted.profile.name}` : ''}
                  </span>
                  <span className="font-mono tabular-nums">Run at {lastSubmitted.timestamp}</span>
                </div>

                {lastSubmitted.savedToCohort && (
                  <div className="flex items-center gap-2 text-xs text-[#0F6E6E]">
                    <CheckCircle2 className="w-4 h-4 shrink-0" />
                    <span>Saved to Clinical Cohort Registry ({cohort.length} total records)</span>
                  </div>
                )}

                <div className="pt-1 flex items-baseline justify-between gap-3">
                  <div>
                    <p className="text-xs text-[#64748B]">Predicted Primary Outcome</p>
                    <h2 className="mt-0.5 font-serif text-3xl font-semibold text-[#0F172A]">
                      {analysisOutput.mc.predictedClass}
                    </h2>
                  </div>
                  <span className={`text-xs font-semibold ${riskSummary.color}`}>
                    {riskSummary.label}
                  </span>
                </div>

                <p className="text-xs font-mono tabular-nums text-[#64748B]">
                  Confidence: {analysisOutput.mc.confidence.toFixed(1)}% · Age {lastSubmitted.profile.age}y · BP{' '}
                  {lastSubmitted.profile.systolicBP} mmHg · Glucose {lastSubmitted.profile.avgGlucose} mg/dL
                </p>

                {/* Subtype Probability Bars */}
                <div className="space-y-3 pt-2">
                  {STROKE_CLASSES.map((cls) => {
                    const pct = analysisOutput.mc.probabilities[cls];
                    const isTop = cls === analysisOutput.mc.predictedClass;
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
                          <div className={`h-full ${barColor}`} style={{ width: `${Math.max(2, pct)}%` }} />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Quantitative Prognosis & Regression Grid */}
              <div className="p-6 grid grid-cols-3 gap-4">
                <div>
                  <p className="text-[11px] text-[#64748B]">10-Yr Hazard</p>
                  <p className="mt-1 font-mono tabular-nums text-xl font-semibold text-[#0F172A]">
                    {analysisOutput.reg.predictedTenYearRisk.toFixed(1)}%
                  </p>
                </div>
                <div>
                  <p className="text-[11px] text-[#64748B]">Est. NIHSS</p>
                  <p className="mt-1 font-mono tabular-nums text-xl font-semibold text-[#0F172A]">
                    {analysisOutput.reg.predictedNIHSS.toFixed(1)}
                    <span className="text-[11px] text-[#64748B] ml-0.5">pts</span>
                  </p>
                </div>
                <div>
                  <p className="text-[11px] text-[#64748B]">90-Day mRS</p>
                  <p className="mt-1 font-mono tabular-nums text-xl font-semibold text-[#0F172A]">
                    {analysisOutput.mt.expectedMRS90.toFixed(1)}
                    <span className="text-[11px] text-[#64748B] ml-0.5">/6</span>
                  </p>
                </div>
                <div>
                  <p className="text-[11px] text-[#64748B]">Acute Risk</p>
                  <p className="mt-1 font-mono tabular-nums text-xl font-semibold text-[#0F172A]">
                    {analysisOutput.mt.acuteRiskProb.toFixed(1)}%
                  </p>
                </div>
                <div>
                  <p className="text-[11px] text-[#64748B]">1-Yr Recur</p>
                  <p className="mt-1 font-mono tabular-nums text-xl font-semibold text-[#B9382C]">
                    {analysisOutput.mt.recurrenceRisk1Yr.toFixed(1)}%
                  </p>
                </div>
                <div>
                  <p className="text-[11px] text-[#64748B]">Acute Stay</p>
                  <p className="mt-1 font-mono tabular-nums text-xl font-semibold text-[#0F172A]">
                    {analysisOutput.reg.predictedLOS.toFixed(1)}
                    <span className="text-[11px] text-[#64748B] ml-0.5">d</span>
                  </p>
                </div>
              </div>

              {/* Anomaly + Structured Care Path */}
              <div className="p-6 space-y-4">
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <p className="text-xs text-[#64748B]">One-Class Novelty Check</p>
                    <div className="mt-1 flex items-center gap-1.5">
                      {analysisOutput.oc.isAnomaly ? (
                        <AlertTriangle className="w-4 h-4 text-[#B9382C] shrink-0" />
                      ) : (
                        <CheckCircle2 className="w-4 h-4 text-[#0F6E6E] shrink-0" />
                      )}
                      <span
                        className={`text-xs font-semibold ${
                          analysisOutput.oc.isAnomaly ? 'text-[#B9382C]' : 'text-[#0F6E6E]'
                        }`}
                      >
                        {analysisOutput.oc.anomalyLabel}
                      </span>
                    </div>
                  </div>
                  <span className="font-mono text-[11px] tabular-nums text-[#64748B]">
                    d = {analysisOutput.oc.mahalanobisDistance.toFixed(2)} σ
                  </span>
                </div>

                <div className="pt-3 border-t border-[#DDE3EC]">
                  <p className="text-xs text-[#64748B] mb-1.5">Recommended 5-Stage Care Trajectory</p>
                  <p className="text-xs font-medium text-[#0F172A] leading-relaxed">
                    {analysisOutput.struct.pathSummary}
                  </p>
                </div>

                {lastSubmitted.profile.notes && (
                  <div className="pt-3 border-t border-[#DDE3EC]">
                    <p className="text-xs text-[#64748B] mb-1">Intake Notes</p>
                    <p className="text-xs text-[#475569]">{lastSubmitted.profile.notes}</p>
                  </div>
                )}

                <div className="pt-3 border-t border-[#DDE3EC] flex flex-wrap items-center gap-2.5">
                  <button
                    type="button"
                    onClick={() => onOpenInPredictor(lastSubmitted.profile)}
                    className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-[#0F172A] hover:bg-[#1E4E8C] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    <span>Explore What-If Sliders</span>
                    <ArrowRight className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={onOpenRegistry}
                    className="px-4 py-2 text-xs font-medium text-[#475569] bg-[#F6F7F9] border border-[#DDE3EC] hover:text-[#0F172A] hover:border-[#0F172A] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    View Cohort Registry
                  </button>
                </div>
              </div>
            </>
          )}
        </aside>
      </div>

      {/* Recently Added Custom Patients Ledger */}
      <section className="bg-white border border-[#DDE3EC] p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-[#DDE3EC] pb-4">
          <div className="flex items-center gap-2.5">
            <UserPlus className="w-4 h-4 text-[#1E4E8C]" />
            <div>
              <h2 className="font-serif text-xl font-semibold text-[#0F172A]">
                Custom Added Patients
              </h2>
              <p className="text-xs text-[#64748B]">
                Patients registered through this intake form are live across the Predictor, Techniques Lab, and Benchmark Registry.
              </p>
            </div>
          </div>
          <span className="font-mono text-xs tabular-nums text-[#64748B]">
            {customPatients.length} {customPatients.length === 1 ? 'record' : 'records'} added
          </span>
        </div>

        {customPatients.length === 0 ? (
          <p className="text-sm text-[#64748B] py-4">
            No custom patients added yet. Submit the intake form above with <strong>Save patient record into the Clinical Cohort Registry</strong> checked to list them here.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-[#DDE3EC] text-[#64748B]">
                  <th className="py-2.5 text-left font-medium">Patient ID</th>
                  <th className="py-2.5 text-left font-medium">Name</th>
                  <th className="py-2.5 text-right font-medium">Age</th>
                  <th className="py-2.5 text-right font-medium">Sys. BP</th>
                  <th className="py-2.5 text-right font-medium">Glucose</th>
                  <th className="py-2.5 text-right font-medium">BMI</th>
                  <th className="py-2.5 text-left pl-4 font-medium">Predicted Class</th>
                  <th className="py-2.5 text-right font-medium">10-Yr Risk</th>
                  <th className="py-2.5 text-right font-medium">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#DDE3EC]">
                {customPatients.map((rec) => (
                  <tr key={rec.id} className="hover:bg-[#F9FAFC]">
                    <td className="py-2.5 font-mono font-medium text-[#0F172A]">{rec.id}</td>
                    <td className="py-2.5 text-[#0F172A]">{rec.name || '—'}</td>
                    <td className="py-2.5 text-right font-mono tabular-nums">{rec.age}</td>
                    <td className="py-2.5 text-right font-mono tabular-nums">{rec.systolicBP}</td>
                    <td className="py-2.5 text-right font-mono tabular-nums">{rec.avgGlucose}</td>
                    <td className="py-2.5 text-right font-mono tabular-nums text-[#475569]">
                      {rec.bmi !== null ? rec.bmi.toFixed(1) : 'Missing'}
                    </td>
                    <td className="py-2.5 pl-4 font-medium text-[#0F172A]">{rec.actualClass}</td>
                    <td className="py-2.5 text-right font-mono tabular-nums text-[#1E4E8C]">
                      {rec.actualTenYearRisk.toFixed(1)}%
                    </td>
                    <td className="py-2.5 text-right">
                      <div className="inline-flex items-center gap-3">
                        <button
                          type="button"
                          onClick={() => {
                            setLastSubmitted({
                              profile: rec,
                              savedToCohort: true,
                              timestamp: 'Saved record',
                            });
                          }}
                          className="text-xs font-medium text-[#475569] hover:text-[#0F172A] cursor-pointer whitespace-nowrap"
                        >
                          Inspect
                        </button>
                        <button
                          type="button"
                          onClick={() => onOpenInPredictor(rec)}
                          className="text-xs font-medium text-[#1E4E8C] hover:underline cursor-pointer whitespace-nowrap"
                        >
                          Predict →
                        </button>
                        <button
                          type="button"
                          aria-label={`Remove ${rec.id}`}
                          onClick={() => onRemoveCustomPatient(rec.id)}
                          className="text-[#64748B] hover:text-[#B9382C] cursor-pointer"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
