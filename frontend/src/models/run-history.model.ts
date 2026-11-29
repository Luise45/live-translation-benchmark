export type RunStatus = 'completed' | 'failed';
export type SortOrder = 'ascending' | 'descending';
export type PeriodOption = 'all' | '7-days' | '30-days' | 'custom';
export type DetailsTab = 'overview' | 'testcases';

export type CandidateScoreSet = {
  accuracy: number | null;
  criticalInfo: number | null;
  latency: number | null;
  robustness: number | null;
  reliability: number | null;
};

export type DiagnosticItem = {
  label: string;
  value: string;
  isMissing?: boolean;
};

export type DiagnosticGroup = {
  title: string;
  items: DiagnosticItem[];
};

export type RepeatMeasurement = {
  id: string;
  label: string;
  technicalStatus: 'Abgeschlossen' | 'Fehlgeschlagen';
  rawValues: { label: string; value: string }[];
  errorReason?: string;
};

export type TestVariation = {
  id: string;
  name: string;
  technicalStatus: 'Abgeschlossen' | 'Fehlgeschlagen';
  summaryValues: { label: string; value: string }[];
  repeatMeasurements: RepeatMeasurement[];
};

export type TestCase = {
  id: string;
  title: string;
  language: string;
  variations: TestVariation[];
};

export type CandidateTestsetGroup = {
  id: string;
  name: string;
  testCases: TestCase[];
};

export type CandidateResult = {
  id: string;
  name: string;
  modelName: string;
  architecture: string;
  coverageSupported: number;
  coverageRequired: number;
  overallScore: number | null;
  overallScoreNote?: string;
  scores: CandidateScoreSet;
  diagnosticGroups: DiagnosticGroup[];
  testsetGroups: CandidateTestsetGroup[];
};

export type BenchmarkRun = {
  id: number;
  finishedAtLabel: string;
  finishedAtDate: string;
  status: RunStatus;
  testsets: string[];
  languages: string[];
  candidates: CandidateResult[];
};

export type AdvancedFilters = {
  sortOrder: SortOrder;
  statuses: RunStatus[];
  period: PeriodOption;
  customStart: string;
  customEnd: string;
};
