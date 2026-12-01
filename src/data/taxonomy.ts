export type TechniqueId =
  | 'multitask'
  | 'semi-supervised'
  | 'large-scale'
  | 'test-framework'
  | 'graphical'
  | 'regression'
  | 'structured-output'
  | 'preprocessing'
  | 'multi-class'
  | 'one-class'
  | 'gui';

export type ToolkitName =
  | 'Shogun'
  | 'Scikit-Learn'
  | 'MLPY'
  | 'Nieme'
  | 'Dlib'
  | 'Weka'
  | 'Java Machine Learning'
  | 'Torch 3'
  | 'Torch 7'
  | 'PyBrain'
  | 'PyML'
  | 'Orange'
  | 'Kernlab';

export interface ToolkitPairing {
  id: string;
  label: string;
  tools: ToolkitName[];
  algorithm: string;
  clinicalRole: string;
  complexity: string;
}

export interface TechniqueDefinition {
  id: TechniqueId;
  index: string;
  title: string;
  shortTitle: string;
  clinicalPurpose: string;
  mathematicalObjective: string;
  pairings: ToolkitPairing[];
  tools: ToolkitName[];
  targetView: 'lab' | 'workflow' | 'benchmark';
}

export const ALL_TOOLKITS: ToolkitName[] = [
  'Shogun',
  'Scikit-Learn',
  'MLPY',
  'Nieme',
  'Dlib',
  'Weka',
  'Java Machine Learning',
  'Torch 3',
  'Torch 7',
  'PyBrain',
  'PyML',
  'Orange',
  'Kernlab',
];

export const TECHNIQUE_TAXONOMY: TechniqueDefinition[] = [
  {
    id: 'preprocessing',
    index: '01',
    title: 'Preprocessing & Feature Conditioning',
    shortTitle: 'Preprocessing',
    clinicalPurpose:
      'Imputes missing BMI and fasting glucose readings, standardizes disparate clinical scales, mitigates stroke class imbalance via SMOTE, and ranks biomarkers by Information Gain.',
    mathematicalObjective: 'z_ij = (x_ij - mu_j) / sigma_j ; IG(Y, X_j) = H(Y) - H(Y | X_j)',
    tools: ['Nieme', 'Shogun', 'Java Machine Learning', 'Orange', 'PyML', 'Dlib', 'Kernlab', 'Weka'],
    targetView: 'lab',
    pairings: [
      {
        id: 'nieme-shogun',
        label: 'Nieme & Shogun',
        tools: ['Nieme', 'Shogun'],
        algorithm: 'Z-Score + Kernel Centering Pipeline',
        clinicalRole: 'Normalizes continuous hemodynamics prior to multi-kernel stroke learning.',
        complexity: 'O(n · d)',
      },
      {
        id: 'java-ml',
        label: 'Java Machine Learning',
        tools: ['Java Machine Learning'],
        algorithm: 'Filter-Based Gain Ratio & Median Imputation',
        clinicalRole: 'Eliminates redundant lab covariates and handles missing hospital intake records.',
        complexity: 'O(n · d log n)',
      },
      {
        id: 'orange-pyml',
        label: 'Orange & PyML',
        tools: ['Orange', 'PyML'],
        algorithm: 'Interactive Discretization & L2 Feature Normalization',
        clinicalRole: 'Bins age and systolic pressure into clinically interpretable risk strata.',
        complexity: 'O(n · d)',
      },
      {
        id: 'dlib-kernlab',
        label: 'Dlib & Kernlab',
        tools: ['Dlib', 'Kernlab'],
        algorithm: 'Robust IQR Scaling & Kernel PCA Projection',
        clinicalRole: 'Compresses correlated metabolic risk factors while resisting extreme glucose spikes.',
        complexity: 'O(n · d^2)',
      },
      {
        id: 'weka',
        label: 'Weka',
        tools: ['Weka'],
        algorithm: 'SMOTE Minority Oversampling & Attribute Selection',
        clinicalRole: 'Balances rare hemorrhagic and ischemic events against non-stroke baseline records.',
        complexity: 'O(k · n_min · d)',
      },
    ],
  },
  {
    id: 'multi-class',
    index: '02',
    title: 'Multi-Class Classification',
    shortTitle: 'Multi-Class',
    clinicalPurpose:
      'Separates patient presentations into four clinical outcomes: No Stroke, Ischemic Stroke, Hemorrhagic Stroke, and Transient Ischemic Attack (TIA).',
    mathematicalObjective: 'P(y = c | x) = exp(w_c^T phi(x) + b_c) / Sum_k exp(w_k^T phi(x) + b_k)',
    tools: [
      'Scikit-Learn',
      'PyBrain',
      'Torch 3',
      'MLPY',
      'PyML',
      'Java Machine Learning',
      'Nieme',
      'Kernlab',
      'Weka',
      'Shogun',
    ],
    targetView: 'lab',
    pairings: [
      {
        id: 'scikit-learn',
        label: 'Scikit-Learn',
        tools: ['Scikit-Learn'],
        algorithm: 'Calibrated Multinomial Logistic & Gradient Boosting',
        clinicalRole: 'Produces calibrated subtype probabilities for emergency triage thresholds.',
        complexity: 'O(C · n · d)',
      },
      {
        id: 'pybrain-torch3',
        label: 'PyBrain & Torch 3',
        tools: ['PyBrain', 'Torch 3'],
        algorithm: 'Feedforward Multilayer Perceptron (Softmax Head)',
        clinicalRole: 'Captures nonlinear interactions between atrial fibrillation, age, and hypertension.',
        complexity: 'O(E · n · h · d)',
      },
      {
        id: 'mlpy-pyml',
        label: 'MLPY & PyML',
        tools: ['MLPY', 'PyML'],
        algorithm: 'One-vs-One RBF Support Vector Machine',
        clinicalRole: 'Maximizes subtype margins in high-dimensional vascular biomarker space.',
        complexity: 'O(n^2 · d)',
      },
      {
        id: 'java-ml',
        label: 'Java Machine Learning',
        tools: ['Java Machine Learning'],
        algorithm: 'Random Forest & K-Nearest Subtype Ensemble',
        clinicalRole: 'Provides stable non-parametric voting across heterogeneous EHR fields.',
        complexity: 'O(T · n log n · sqrt(d))',
      },
      {
        id: 'nieme-kernlab',
        label: 'Nieme & Kernlab',
        tools: ['Nieme', 'Kernlab'],
        algorithm: 'Kernel Fisher Discriminant & Gaussian Process Classifier',
        clinicalRole: 'Projects ischemic vs. hemorrhagic boundaries using anisotropic radial kernels.',
        complexity: 'O(n^2 · C)',
      },
      {
        id: 'weka-shogun',
        label: 'Weka & Shogun',
        tools: ['Weka', 'Shogun'],
        algorithm: 'Multiple Kernel Learning (MKL) + J48 Decision Ensemble',
        clinicalRole: 'Combines structured clinical rules with multi-kernel vascular feature fusion.',
        complexity: 'O(M · n^2)',
      },
    ],
  },
  {
    id: 'one-class',
    index: '03',
    title: 'One-Class Classification',
    shortTitle: 'One-Class',
    clinicalPurpose:
      'Flags cryptogenic stroke presentations, rare younger-onset vascular anomalies, and out-of-distribution metabolic profiles without requiring labeled rare subtypes.',
    mathematicalObjective: 'f(x) = sgn( Sum_i alpha_i K(x_i, x) - rho ) ;  min 1/2 ||w||^2 + 1/(nu·n) Sum xi_i - rho',
    tools: ['PyML', 'Scikit-Learn', 'Dlib', 'Kernlab', 'Weka', 'Shogun'],
    targetView: 'lab',
    pairings: [
      {
        id: 'pyml-sklearn',
        label: 'PyML & Scikit-Learn',
        tools: ['PyML', 'Scikit-Learn'],
        algorithm: 'One-Class RBF SVM (nu-Parametrized)',
        clinicalRole: 'Encloses typical vascular cohorts and flags atypical cryptogenic patients.',
        complexity: 'O(n^2 · d)',
      },
      {
        id: 'dlib-kernlab',
        label: 'Dlib & Kernlab',
        tools: ['Dlib', 'Kernlab'],
        algorithm: 'Support Vector Data Description (SVDD) Hypersphere',
        clinicalRole: 'Computes minimum-volume hypersphere around baseline neurovascular physiology.',
        complexity: 'O(n^2 · d)',
      },
      {
        id: 'weka-shogun',
        label: 'Weka & Shogun',
        tools: ['Weka', 'Shogun'],
        algorithm: 'Kernel Density & One-Class LibSVM Boundary',
        clinicalRole: 'Identifies extreme systolic/glucose outliers before acute clinical scoring.',
        complexity: 'O(n · d)',
      },
    ],
  },
  {
    id: 'regression',
    index: '04',
    title: 'Clinical Regression Modeling',
    shortTitle: 'Regression',
    clinicalPurpose:
      'Estimates continuous 10-year stroke risk percentage, projected NIHSS stroke severity (0–42), and expected acute hospital length of stay.',
    mathematicalObjective: 'min_w  1/n Sum_i L_eps(y_i, w^T phi(x_i)) + lambda ||w||_2^2',
    tools: [
      'Java Machine Learning',
      'PyML',
      'Orange',
      'Nieme',
      'Dlib',
      'Kernlab',
      'Weka',
      'Shogun',
      'Torch 3',
      'Scikit-Learn',
      'PyBrain',
    ],
    targetView: 'lab',
    pairings: [
      {
        id: 'java-ml',
        label: 'Java Machine Learning',
        tools: ['Java Machine Learning'],
        algorithm: 'Regularized Linear & M5 Model Tree Regression',
        clinicalRole: 'Delivers interpretable linear weights for baseline arterial risk estimation.',
        complexity: 'O(n · d^2)',
      },
      {
        id: 'pyml-orange',
        label: 'PyML & Orange',
        tools: ['PyML', 'Orange'],
        algorithm: 'Ridge Regression & Spline Additive Curve Fitting',
        clinicalRole: 'Models nonlinear age-by-pressure escalation curves.',
        complexity: 'O(n · d^2)',
      },
      {
        id: 'nieme-dlib',
        label: 'Nieme & Dlib',
        tools: ['Nieme', 'Dlib'],
        algorithm: 'Kernel Ridge Regression (KRR)',
        clinicalRole: 'Estimates continuous NIHSS neurological deficit scores with closed-form regularization.',
        complexity: 'O(n^3)',
      },
      {
        id: 'kernlab-weka',
        label: 'Kernlab & Weka',
        tools: ['Kernlab', 'Weka'],
        algorithm: 'Gaussian Process & Epsilon-SVR Regression',
        clinicalRole: 'Produces calibrated prediction intervals around 10-year stroke hazard.',
        complexity: 'O(n^2 · d)',
      },
      {
        id: 'shogun-torch3',
        label: 'Shogun & Torch 3',
        tools: ['Shogun', 'Torch 3'],
        algorithm: 'Multi-Kernel Support Vector Regression',
        clinicalRole: 'Fuses metabolic and cardiovascular kernels for hospital stay estimation.',
        complexity: 'O(M · n^2)',
      },
      {
        id: 'scikit-learn',
        label: 'Scikit-Learn',
        tools: ['Scikit-Learn'],
        algorithm: 'ElasticNet & Huber Robust Regression',
        clinicalRole: 'Resists outlier blood glucose records while performing automatic sparsity selection.',
        complexity: 'O(k · n · d)',
      },
      {
        id: 'pybrain',
        label: 'PyBrain',
        tools: ['PyBrain'],
        algorithm: 'Backpropagation Neural Regressor',
        clinicalRole: 'Captures compound interaction effects across multi-morbid risk indicators.',
        complexity: 'O(E · n · h · d)',
      },
    ],
  },
  {
    id: 'multitask',
    index: '05',
    title: 'Multitask Learning',
    shortTitle: 'Multitask',
    clinicalPurpose:
      'Jointly learns three correlated clinical endpoints — Acute Stroke Risk, 90-Day Modified Rankin Recovery (mRS), and 1-Year Recurrence Hazard — sharing latent neurovascular representations.',
    mathematicalObjective: 'min_W  Sum_{t=1}^T L_t(X w_t, y_t) + lambda_1 ||W||_{2,1} + lambda_2 Tr(W Omega^{-1} W^T)',
    tools: ['Shogun'],
    targetView: 'lab',
    pairings: [
      {
        id: 'shogun',
        label: 'Shogun',
        tools: ['Shogun'],
        algorithm: 'Multi-Task L2,1 Regularized Shared Subspace (CMultitaskL12Logistic)',
        clinicalRole: 'Transfers statistical strength between acute onset, disability recovery, and recurrence.',
        complexity: 'O(T · n · d)',
      },
    ],
  },
  {
    id: 'semi-supervised',
    index: '06',
    title: 'Semi-Supervised Learning',
    shortTitle: 'Semi-Supervised',
    clinicalPurpose:
      'Leverages large pools of unlabeled electronic health records alongside a small verified neurology cohort via iterative self-training and affinity graph label propagation.',
    mathematicalObjective: 'min_F  Sum_{i in L} ||F_i - Y_i||^2 + mu Sum_{i,j} W_ij ||F_i - F_j||^2',
    tools: ['Scikit-Learn'],
    targetView: 'lab',
    pairings: [
      {
        id: 'scikit-learn',
        label: 'Scikit-Learn',
        tools: ['Scikit-Learn'],
        algorithm: 'LabelSpreading & Confidence-Thresholded SelfTrainingClassifier',
        clinicalRole: 'Expands stroke screening recall when adjudicated imaging labels are scarce.',
        complexity: 'O(I · n^2)',
      },
    ],
  },
  {
    id: 'large-scale',
    index: '07',
    title: 'Large Scale Learning',
    shortTitle: 'Large Scale',
    clinicalPurpose:
      'Streams hundreds of thousands of population-level primary-care records using out-of-core stochastic gradient updates with bounded memory footprints.',
    mathematicalObjective: 'w_{t+1} = w_t - eta_t ( grad L(w_t; x_B, y_B) + lambda w_t )',
    tools: ['MLPY', 'Nieme', 'Dlib', 'Shogun'],
    targetView: 'lab',
    pairings: [
      {
        id: 'mlpy',
        label: 'MLPY',
        tools: ['MLPY'],
        algorithm: 'Large-Scale Linear SVM (LibLinear / Primal Coordinate Descent)',
        clinicalRole: 'Trains population-wide stroke hazard screens in linear time.',
        complexity: 'O(n · d)',
      },
      {
        id: 'nieme',
        label: 'Nieme',
        tools: ['Nieme'],
        algorithm: 'Streaming Mini-Batch Stochastic Descent',
        clinicalRole: 'Processes incremental regional hospital registries without full RAM load.',
        complexity: 'O(B · d / step)',
      },
      {
        id: 'dlib-shogun',
        label: 'Dlib & Shogun',
        tools: ['Dlib', 'Shogun'],
        algorithm: 'Pegasos SGD & Optimized C++ Streaming Kernel Approximation',
        clinicalRole: 'Maintains high throughput with Nystrom / Random Fourier stroke feature maps.',
        complexity: 'O(n · D_rff)',
      },
    ],
  },
  {
    id: 'structured-output',
    index: '08',
    title: 'Structured Output Learning',
    shortTitle: 'Structured Output',
    clinicalPurpose:
      'Decodes the optimal 5-stage clinical progression sequence — Baseline Risk → Prodromal Window → Acute Subtype → Triage Pathway → 90-Day Recovery — respecting clinical transition constraints.',
    mathematicalObjective: 'y* = argmax_{y in Y} Sum_{s=1}^5 ( Psi_unary(x, y_s) + Psi_pair(y_{s-1}, y_s) )',
    tools: ['Nieme', 'Shogun'],
    targetView: 'lab',
    pairings: [
      {
        id: 'nieme',
        label: 'Nieme',
        tools: ['Nieme'],
        algorithm: 'Linear-Chain Conditional Random Field (CRF)',
        clinicalRole: 'Models probabilistic state transitions across acute stroke intervention stages.',
        complexity: 'O(S · |Y|^2)',
      },
      {
        id: 'shogun',
        label: 'Shogun',
        tools: ['Shogun'],
        algorithm: 'Structured SVM (SO-SVM) with Cutting-Plane Viterbi Inference',
        clinicalRole: 'Optimizes Hamming-loss margin across multi-step clinical care trajectories.',
        complexity: 'O(I · S · |Y|^2)',
      },
    ],
  },
  {
    id: 'graphical',
    index: '09',
    title: 'Graphical Probabilistic Modeling',
    shortTitle: 'Graphical',
    clinicalPurpose:
      'Constructs an interpretable neurovascular dependency network quantifying conditional pathways from demographic and metabolic risk factors to cerebral perfusion and stroke subtypes.',
    mathematicalObjective: 'P(X_1, ..., X_p) = Prod_{j=1}^p P(X_j | Pa_G(X_j))',
    tools: ['Scikit-Learn', 'Torch 3', 'PyBrain', 'PyML', 'Orange', 'Nieme', 'Weka'],
    targetView: 'lab',
    pairings: [
      {
        id: 'scikit-learn',
        label: 'Scikit-Learn',
        tools: ['Scikit-Learn'],
        algorithm: 'GraphicalLasso Sparse Inverse Covariance Estimation',
        clinicalRole: 'Uncovers direct conditional partial correlations between clinical biomarkers.',
        complexity: 'O(p^3)',
      },
      {
        id: 'torch3',
        label: 'Torch 3',
        tools: ['Torch 3'],
        algorithm: 'Factor Graph & Energy-Based Belief Network',
        clinicalRole: 'Propagates latent vascular perfusion beliefs under incomplete observations.',
        complexity: 'O(E · |V|)',
      },
      {
        id: 'pybrain-pyml',
        label: 'PyBrain & PyML',
        tools: ['PyBrain', 'PyML'],
        algorithm: 'Restricted Boltzmann & Kernel Dependency Graph',
        clinicalRole: 'Models joint co-occurrence of atrial fibrillation, heart disease, and ischemia.',
        complexity: 'O(n · p^2)',
      },
      {
        id: 'orange',
        label: 'Orange',
        tools: ['Orange'],
        algorithm: 'Interactive Bayesian Network & Nomogram Explorer',
        clinicalRole: 'Visualizes log-odds risk factor contributions for clinician explanation.',
        complexity: 'O(p^2 · n)',
      },
      {
        id: 'nieme-weka',
        label: 'Nieme & Weka',
        tools: ['Nieme', 'Weka'],
        algorithm: 'K2 / Hill-Climbing BayesNet Structure Learner',
        clinicalRole: 'Infers directed acyclic causal risk graphs directly from cohort tables.',
        complexity: 'O(p^2 · 2^k)',
      },
    ],
  },
  {
    id: 'test-framework',
    index: '10',
    title: 'Validation & Test Framework',
    shortTitle: 'Test Framework',
    clinicalPurpose:
      'Audits discrimination (ROC-AUC), sensitivity/specificity, Brier calibration, and stratified K-Fold cross-validation variance across every modeling framework.',
    mathematicalObjective: 'CV_K = 1/K Sum_{k=1}^K M(f_{-k}, D_k) ;  Brier = 1/n Sum (p_i - y_i)^2',
    tools: ['Dlib', 'Shogun', 'Weka', 'Nieme', 'Scikit-Learn', 'Java Machine Learning'],
    targetView: 'benchmark',
    pairings: [
      {
        id: 'dlib-shogun',
        label: 'Dlib & Shogun',
        tools: ['Dlib', 'Shogun'],
        algorithm: 'Stratified K-Fold Cross-Validation & ROC-AUC Harness',
        clinicalRole: 'Verifies out-of-sample kernel generalization across stroke incidence strata.',
        complexity: 'O(K · Train)',
      },
      {
        id: 'weka-nieme',
        label: 'Weka & Nieme',
        tools: ['Weka', 'Nieme'],
        algorithm: 'Experimenter Paired T-Test & Confusion Matrix Suite',
        clinicalRole: 'Tests statistical significance between competing stroke classifiers.',
        complexity: 'O(R · K · Train)',
      },
      {
        id: 'scikit-learn',
        label: 'Scikit-Learn',
        tools: ['Scikit-Learn'],
        algorithm: 'GridSearchCV, Precision-Recall & Calibration Reliability',
        clinicalRole: 'Ensures predicted stroke probabilities match observed clinical event rates.',
        complexity: 'O(G · K · Train)',
      },
      {
        id: 'java-ml',
        label: 'Java Machine Learning',
        tools: ['Java Machine Learning'],
        algorithm: 'CrossValidation & Per-Class Performance Measure Suite',
        clinicalRole: 'Computes sensitivity, specificity, and Kappa agreement per subtype.',
        complexity: 'O(K · n)',
      },
    ],
  },
  {
    id: 'gui',
    index: '11',
    title: 'Graphical User Interface Workflows',
    shortTitle: 'Visual GUI',
    clinicalPurpose:
      'Provides interactive node-and-wire visual workflow composition inspired by Weka KnowledgeFlow, Orange Canvas, Dlib inspectors, and Torch 7 visual pipelines.',
    mathematicalObjective: 'DAG(V, E): Cohort -> Preprocess -> Graph/Feature -> Learner -> Test -> Triage',
    tools: ['Weka', 'Dlib', 'Nieme', 'Orange', 'PyBrain', 'Torch 7'],
    targetView: 'workflow',
    pairings: [
      {
        id: 'weka-dlib',
        label: 'Weka & Dlib',
        tools: ['Weka', 'Dlib'],
        algorithm: 'KnowledgeFlow Inspector & Parameter Explorer Interface',
        clinicalRole: 'Structured tabular experiment setup with instant attribute histograms.',
        complexity: 'Interactive DAG',
      },
      {
        id: 'nieme-orange',
        label: 'Nieme & Orange',
        tools: ['Nieme', 'Orange'],
        algorithm: 'Visual Widget Canvas & Live Signal Propagation',
        clinicalRole: 'Connects preprocessing, graph mining, and scoring widgets visually.',
        complexity: 'Interactive DAG',
      },
      {
        id: 'pybrain-torch7',
        label: 'PyBrain & Torch 7',
        tools: ['PyBrain', 'Torch 7'],
        algorithm: 'Layer-Graph Neural & Tensor Pipeline Studio',
        clinicalRole: 'Inspects layer activations, optimization loss traces, and sequential modules.',
        complexity: 'Interactive DAG',
      },
    ],
  },
];
