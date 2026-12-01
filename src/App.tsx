import { useMemo, useState } from 'react';
import { Menu, X } from 'lucide-react';
import { TechniqueId } from './data/taxonomy';
import {
  BASE_COHORT,
  CohortRecord,
  PRESET_PATIENTS,
  PatientProfile,
  PreprocessingConfig,
  buildCohortRecordFromPatient,
  runTestFramework,
} from './engine/strokeMiningEngine';
import { OverviewAtlas } from './components/OverviewAtlas';
import { AddPatientIntake } from './components/AddPatientIntake';
import { PatientPredictor } from './components/PatientPredictor';
import { TechniquesLab } from './components/TechniquesLab';
import { VisualWorkflowGUI } from './components/VisualWorkflowGUI';
import { MatrixBenchmark } from './components/MatrixBenchmark';

type ActiveView = 'overview' | 'intake' | 'predictor' | 'lab' | 'workflow' | 'benchmark';

const NAV_ITEMS: Array<{ id: ActiveView; label: string }> = [
  { id: 'overview', label: 'Overview' },
  { id: 'predictor', label: 'Predictor' },
  { id: 'lab', label: 'Techniques Lab' },
  { id: 'workflow', label: 'Visual GUI' },
  { id: 'benchmark', label: 'Benchmark' },
];

export default function App() {
  const [activeView, setActiveView] = useState<ActiveView>('overview');
  const [activeTechnique, setActiveTechnique] = useState<TechniqueId>('preprocessing');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [cohort, setCohort] = useState<CohortRecord[]>(() => [...BASE_COHORT]);
  const [patient, setPatient] = useState<PatientProfile>({ ...PRESET_PATIENTS[0].profile });
  const [kFolds, setKFolds] = useState<number>(5);
  const [preprocessingConfig, setPreprocessingConfig] = useState<PreprocessingConfig>({
    toolkitId: 'nieme-shogun',
    imputation: 'knn',
    scaling: 'zscore',
    smote: true,
    featureSelection: 'all',
  });

  const benchmarkResults = useMemo(
    () => runTestFramework(cohort, kFolds, preprocessingConfig),
    [cohort, kFolds, preprocessingConfig],
  );

  const handleNavigate = (view: ActiveView, technique?: TechniqueId) => {
    setActiveView(view);
    if (technique) {
      setActiveTechnique(technique);
    }
    setMobileMenuOpen(false);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleLoadPatient = (record: PatientProfile) => {
    setPatient({
      id: record.id,
      name: record.name,
      notes: record.notes,
      age: record.age,
      systolicBP: record.systolicBP,
      avgGlucose: record.avgGlucose,
      bmi: record.bmi ?? 27.5,
      ldlCholesterol: record.ldlCholesterol,
      hypertension: record.hypertension,
      heartDisease: record.heartDisease,
      atrialFib: record.atrialFib,
      priorTIA: record.priorTIA,
      smoking: record.smoking,
    });
    handleNavigate('predictor');
  };

  const handleAddAndSavePatient = (profile: PatientProfile, saveToCohort: boolean) => {
    setPatient({
      ...profile,
      bmi: profile.bmi ?? 27.5,
    });
    if (saveToCohort) {
      setCohort((prev) => {
        const record = buildCohortRecordFromPatient(profile, prev);
        const withoutDup = prev.filter((item) => item.id !== record.id);
        return [record, ...withoutDup];
      });
    }
  };

  const handleRemoveCustomPatient = (id: string) => {
    setCohort((prev) => prev.filter((item) => !(item.id === id && item.isCustom)));
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#F6F7F9] text-[#0F172A]">
      {/* Strict 3-Zone Top Bar Contract */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur-xs border-b border-[#DDE3EC]">
        <div className="max-w-[1380px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
          {/* Zone 1: Single-line Brand Wordmark */}
          <button
            type="button"
            onClick={() => handleNavigate('overview')}
            className="font-serif text-xl font-semibold tracking-tight text-[#0F172A] whitespace-nowrap shrink-0 cursor-pointer"
          >
            CerebroMine
          </button>

          {/* Zone 2: 5 Concise Single-Line Navigation Links */}
          <nav
            aria-label="Primary navigation"
            className="hidden md:flex items-center gap-7 text-sm font-medium"
          >
            {NAV_ITEMS.map((item) => {
              const isActive = activeView === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleNavigate(item.id)}
                  className={`py-1 transition-colors whitespace-nowrap shrink-0 cursor-pointer border-b-2 ${
                    isActive
                      ? 'text-[#0F172A] border-[#1E4E8C]'
                      : 'text-[#475569] border-transparent hover:text-[#0F172A]'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          {/* Zone 3: 1 Primary Action Button (+ Mobile Menu Toggle on small viewports) */}
          <div className="flex items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={() => handleNavigate('intake')}
              className={`px-4 py-2 text-xs font-medium text-white transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeView === 'intake'
                  ? 'bg-[#0F172A]'
                  : 'bg-[#1E4E8C] hover:bg-[#173D6E]'
              }`}
            >
              Add Patient
            </button>
            <button
              type="button"
              aria-label="Toggle menu"
              onClick={() => setMobileMenuOpen((v) => !v)}
              className="md:hidden p-2 text-[#0F172A] border border-[#DDE3EC] cursor-pointer"
            >
              {mobileMenuOpen ? <X className="w-4 h-4" /> : <Menu className="w-4 h-4" />}
            </button>
          </div>
        </div>

        {/* Mobile Nav Drawer */}
        {mobileMenuOpen && (
          <nav className="md:hidden bg-white border-t border-[#DDE3EC] px-6 py-3 flex flex-col gap-1">
            {NAV_ITEMS.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => handleNavigate(item.id)}
                className={`py-2.5 text-left text-sm font-medium cursor-pointer ${
                  activeView === item.id ? 'text-[#1E4E8C]' : 'text-[#475569]'
                }`}
              >
                {item.label}
              </button>
            ))}
            <button
              type="button"
              onClick={() => handleNavigate('intake')}
              className={`py-2.5 text-left text-sm font-medium cursor-pointer ${
                activeView === 'intake' ? 'text-[#1E4E8C]' : 'text-[#475569]'
              }`}
            >
              Add Patient
            </button>
          </nav>
        )}
      </header>

      {/* Main Content Container */}
      <main className="flex-1 max-w-[1380px] w-full mx-auto px-6 pt-8">
        {activeView === 'overview' && (
          <OverviewAtlas
            cohort={cohort}
            benchmarkResults={benchmarkResults}
            onNavigateView={handleNavigate}
          />
        )}

        {activeView === 'intake' && (
          <AddPatientIntake
            cohort={cohort}
            preprocessingConfig={preprocessingConfig}
            onAddAndSavePatient={handleAddAndSavePatient}
            onOpenInPredictor={handleLoadPatient}
            onRemoveCustomPatient={handleRemoveCustomPatient}
            onOpenRegistry={() => handleNavigate('benchmark')}
          />
        )}

        {activeView === 'predictor' && (
          <PatientPredictor
            cohort={cohort}
            patient={patient}
            onChangePatient={setPatient}
            preprocessingConfig={preprocessingConfig}
            onOpenAddPatient={() => handleNavigate('intake')}
          />
        )}

        {activeView === 'lab' && (
          <TechniquesLab
            cohort={cohort}
            patient={patient}
            activeTechnique={activeTechnique}
            onSelectTechnique={setActiveTechnique}
            preprocessingConfig={preprocessingConfig}
            onUpdatePreprocessing={setPreprocessingConfig}
          />
        )}

        {activeView === 'workflow' && (
          <VisualWorkflowGUI
            cohort={cohort}
            patient={patient}
            preprocessingConfig={preprocessingConfig}
            onUpdatePreprocessing={setPreprocessingConfig}
          />
        )}

        {activeView === 'benchmark' && (
          <MatrixBenchmark
            cohort={cohort}
            preprocessingConfig={preprocessingConfig}
            kFolds={kFolds}
            onChangeKFolds={setKFolds}
            onLoadPatient={handleLoadPatient}
            onOpenTechnique={(view, tech) => handleNavigate(view, tech)}
            onOpenAddPatient={() => handleNavigate('intake')}
          />
        )}
      </main>

      {/* Quiet Clinical Editorial Footer */}
      <footer className="border-t border-[#DDE3EC] bg-white">
        <div className="max-w-[1380px] mx-auto px-6 py-6 flex flex-col sm:flex-row items-center justify-between gap-3 text-xs text-[#64748B]">
          <span>
            CerebroMine · Stroke Analysis & Clinical Data Mining Workbench
          </span>
          <span>
            Shogun · Scikit-Learn · MLPY · Nieme · Dlib · Weka · Java-ML · Torch 3/7 · PyBrain · PyML · Orange · Kernlab
          </span>
        </div>
      </footer>
    </div>
  );
}
