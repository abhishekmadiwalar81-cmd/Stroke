import { useState } from 'react';
import { ArrowRight, Activity } from 'lucide-react';
import { ALL_TOOLKITS, TECHNIQUE_TAXONOMY, TechniqueId } from '../data/taxonomy';
import { CohortRecord, TestFrameworkEntry } from '../engine/strokeMiningEngine';

interface OverviewAtlasProps {
  cohort: CohortRecord[];
  benchmarkResults: TestFrameworkEntry[];
  onNavigateView: (
    view: 'overview' | 'intake' | 'predictor' | 'lab' | 'workflow' | 'benchmark',
    technique?: TechniqueId,
  ) => void;
}

const ATLAS_IMAGE = '/src/assets/images/cerebral_vascular_atlas_1795941397820.jpg';

export function OverviewAtlas({ cohort, benchmarkResults, onNavigateView }: OverviewAtlasProps) {
  const [imgError, setImgError] = useState(false);
  const [selectedToolkitFilter, setSelectedToolkitFilter] = useState<string>('All');

  const topBenchmark = benchmarkResults.reduce(
    (best, curr) => (curr.auc > best.auc ? curr : best),
    benchmarkResults[0],
  );

  const strokeCases = cohort.filter((c) => c.actualClass !== 'No Stroke').length;
  const filteredTechniques =
    selectedToolkitFilter === 'All'
      ? TECHNIQUE_TAXONOMY
      : TECHNIQUE_TAXONOMY.filter((t) => t.tools.includes(selectedToolkitFilter as never));

  return (
    <div className="space-y-12 pb-16">
      {/* Asymmetric 2-Column Editorial Hero */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-stretch pt-2">
        <div className="lg:col-span-6 flex flex-col justify-between bg-white border border-[#DDE3EC] p-8 md:p-10">
          <div className="space-y-5">
            <p className="text-xs font-medium tracking-wider text-[#1E4E8C]">
              Neurovascular Data Mining & Clinical Prediction Atlas
            </p>
            <h1 className="font-serif text-4xl sm:text-5xl font-semibold tracking-tight leading-[1.08] text-[#0F172A]">
              Stroke Analysis Across Eleven Learning Paradigms
            </h1>
            <p className="text-[15px] leading-relaxed text-[#475569] max-w-xl">
              An interactive clinical workbench uniting classical and statistical machine learning
              frameworks—from Shogun multitask coupling and Scikit-Learn semi-supervised propagation
              to Nieme structured trajectories, Dlib anomaly boundaries, and Orange visual pipelines.
            </p>
          </div>

          <div className="pt-8 mt-8 border-t border-[#DDE3EC] flex flex-wrap items-center gap-4">
            <button
              type="button"
              onClick={() => onNavigateView('intake')}
              className="inline-flex items-center gap-2 px-5 py-2.5 text-sm font-medium text-white bg-[#1E4E8C] hover:bg-[#173D6E] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <span>Add Patient &amp; Run</span>
              <ArrowRight className="w-4 h-4" />
            </button>
            <button
              type="button"
              onClick={() => onNavigateView('predictor')}
              className="inline-flex items-center gap-2 px-5 py-2.5 text-sm font-medium text-[#0F172A] bg-[#F6F7F9] border border-[#DDE3EC] hover:border-[#0F172A] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <span>Open Live Predictor</span>
            </button>
          </div>
        </div>

        {/* Visual Anchor Plate */}
        <div className="lg:col-span-6 bg-white border border-[#DDE3EC] flex flex-col overflow-hidden">
          <div className="relative flex-1 min-h-[280px] bg-[#F3F5F8] overflow-hidden">
            {!imgError ? (
              <img
                src={ATLAS_IMAGE}
                alt="Minimalist neurovascular cerebral arterial atlas illustration"
                referrerPolicy="no-referrer"
                onError={() => setImgError(true)}
                className="w-full h-full object-cover lg:h-full"
              />
            ) : (
              <div className="w-full h-full flex flex-col items-center justify-center p-8 atlas-grid-bg text-[#475569]">
                <Activity className="w-10 h-10 text-[#B9382C] mb-3" />
                <span className="font-serif text-lg text-[#0F172A]">Cerebral Vascular Reference Plate</span>
              </div>
            )}
          </div>
          <div className="px-6 py-3.5 border-t border-[#DDE3EC] flex items-center justify-between text-xs text-[#64748B]">
            <span>Plate I · Cerebral Arterial Circulation & Perfusion Territories</span>
            <span className="font-mono tabular-nums text-[#0F172A]">4 Subtype Classes</span>
          </div>
        </div>
      </section>

      {/* Full-Width 4-Column Quantitative KPI Strip */}
      <section className="grid grid-cols-2 lg:grid-cols-4 bg-white border border-[#DDE3EC] divide-y lg:divide-y-0 lg:divide-x divide-[#DDE3EC]">
        <div className="p-6">
          <p className="text-xs text-[#64748B]">Clinical Cohort Sample</p>
          <div className="mt-2 flex items-baseline">
            <span className="font-mono tabular-nums text-3xl font-semibold text-[#0F172A]">
              {cohort.length}
            </span>
            <span className="ml-2 text-xs font-mono text-[#64748B]">patients</span>
          </div>
          <p className="mt-1.5 text-xs text-[#475569] font-mono tabular-nums">
            {strokeCases} acute events · {cohort.length - strokeCases} baseline
          </p>
        </div>

        <div className="p-6">
          <p className="text-xs text-[#64748B]">Mining Paradigms</p>
          <div className="mt-2 flex items-baseline">
            <span className="font-mono tabular-nums text-3xl font-semibold text-[#0F172A]">11</span>
            <span className="ml-2 text-xs font-mono text-[#64748B]">techniques</span>
          </div>
          <p className="mt-1.5 text-xs text-[#475569]">
            Preprocessing through Visual GUI
          </p>
        </div>

        <div className="p-6">
          <p className="text-xs text-[#64748B]">Integrated Frameworks</p>
          <div className="mt-2 flex items-baseline">
            <span className="font-mono tabular-nums text-3xl font-semibold text-[#0F172A]">
              {ALL_TOOLKITS.length}
            </span>
            <span className="ml-2 text-xs font-mono text-[#64748B]">toolkits</span>
          </div>
          <p className="mt-1.5 text-xs text-[#475569]">
            Shogun · Scikit-Learn · Weka · Dlib · +9
          </p>
        </div>

        <div className="p-6">
          <p className="text-xs text-[#64748B]">Peak Validation Discrimination</p>
          <div className="mt-2 flex items-baseline">
            <span className="font-mono tabular-nums text-3xl font-semibold text-[#B9382C]">
              {topBenchmark.auc.toFixed(3)}
            </span>
            <span className="ml-2 text-xs font-mono text-[#64748B]">ROC-AUC</span>
          </div>
          <p className="mt-1.5 text-xs text-[#475569]">
            {topBenchmark.label} · 5-Fold Stratified
          </p>
        </div>
      </section>

      {/* Eleven Techniques Coverage Ledger */}
      <section className="space-y-6">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 border-b border-[#DDE3EC] pb-5">
          <div>
            <h2 className="font-serif text-2xl sm:text-3xl font-semibold text-[#0F172A]">
              Complete Data Mining Architecture
            </h2>
            <p className="mt-1.5 text-sm text-[#475569]">
              Filter by machine learning framework or open any technique directly in its interactive engine.
            </p>
          </div>

          <div className="flex items-center gap-2">
            <label htmlFor="toolkit-filter" className="text-xs font-medium text-[#64748B] whitespace-nowrap">
              Filter by Toolkit:
            </label>
            <select
              id="toolkit-filter"
              value={selectedToolkitFilter}
              onChange={(e) => setSelectedToolkitFilter(e.target.value)}
              className="px-3 py-2 text-sm bg-white border border-[#DDE3EC] text-[#0F172A] focus:outline-none focus:border-[#1E4E8C]"
            >
              <option value="All">All 13 Toolkits ({TECHNIQUE_TAXONOMY.length})</option>
              {ALL_TOOLKITS.map((tool) => (
                <option key={tool} value={tool}>
                  {tool}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="bg-white border border-[#DDE3EC] divide-y divide-[#DDE3EC]">
          {filteredTechniques.map((tech) => (
            <div
              key={tech.id}
              className="p-6 grid grid-cols-1 lg:grid-cols-12 gap-4 lg:gap-6 items-start hover:bg-[#F9FAFC] transition-colors"
            >
              <div className="lg:col-span-3">
                <div className="flex items-baseline gap-2.5">
                  <span className="font-mono text-xs text-[#64748B] tabular-nums">{tech.index}.</span>
                  <h3 className="font-serif text-lg font-semibold text-[#0F172A]">{tech.title}</h3>
                </div>
                <p className="mt-2 font-mono text-[11px] text-[#64748B] leading-relaxed break-words">
                  {tech.mathematicalObjective}
                </p>
              </div>

              <div className="lg:col-span-5">
                <p className="text-sm text-[#475569] leading-relaxed">{tech.clinicalPurpose}</p>
                <div className="mt-3 text-xs text-[#64748B]">
                  <span className="font-medium text-[#0F172A]">Tool Pairings: </span>
                  {tech.pairings.map((p) => p.label).join(' · ')}
                </div>
              </div>

              <div className="lg:col-span-4 flex flex-col sm:flex-row lg:flex-col xl:flex-row lg:items-end xl:items-center justify-between lg:justify-end gap-3">
                <span className="text-xs font-mono text-[#64748B] tabular-nums whitespace-nowrap">
                  {tech.pairings.length} {tech.pairings.length === 1 ? 'adapter' : 'adapters'}
                </span>
                <button
                  type="button"
                  onClick={() => onNavigateView(tech.targetView, tech.id)}
                  className="inline-flex items-center justify-center gap-1.5 px-4 py-2 text-xs font-medium text-[#1E4E8C] bg-[#EEF4FB] hover:bg-[#1E4E8C] hover:text-white transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <span>Inspect Module</span>
                  <ArrowRight className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
