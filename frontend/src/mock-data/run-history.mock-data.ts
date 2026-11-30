import type {
  CandidateResult,
  CandidateScoreSet,
  CandidateTestsetGroup,
  DiagnosticGroup,
  BenchmarkRun,
} from '../models/run-history.model';

// Illustrative UI mock data, not real benchmark measurements.

function buildDiagnosticGroups(
  ttfaMedian: string,
  ttfaP95: string,
  turnGap: string,
  timeoutRate: string,
  retryRate: string,
  emptyOutputRate: string,
  metricXScore?: string,
  sttWer?: string,
): DiagnosticGroup[] {
  const groups: DiagnosticGroup[] = [
    {
      title: 'End-to-End-Latenz',
      items: [
        { label: 'TTFA Median', value: ttfaMedian },
        { label: 'TTFA P95', value: ttfaP95 },
        { label: 'Turn Gap', value: turnGap },
      ],
    },
    {
      title: 'Zuverlässigkeit',
      items: [
        { label: 'Timeout-Rate', value: timeoutRate },
        { label: 'Retry-Rate', value: retryRate },
        { label: 'Leere Audioausgabe', value: emptyOutputRate },
      ],
    },
  ];

  if (metricXScore || sttWer) {
    groups.push({
      title: 'Qualitätsdiagnostik',
      items: [
        {
          label: 'MT COMET',
          value: metricXScore ?? 'Nicht verfügbar',
          isMissing: !metricXScore,
        },
        {
          label: 'STT WER',
          value: sttWer ?? 'Nicht verfügbar',
          isMissing: !sttWer,
        },
      ],
    });
  }

  return groups;
}

function buildTestsetGroup(
  testsetName: string,
  languageDirections: string[],
): CandidateTestsetGroup {
  const defaultTitles = [
    'Kundenanfrage',
    'Rechnungsfrage',
    'Vertragsänderung',
    'Terminabstimmung',
    'Beschwerde',
  ];

  return {
    id: testsetName.toLowerCase().replace(/\s+/g, '-'),
    name: testsetName,
    testCases: languageDirections.map((languageDirection, index) => ({
      id: `${testsetName}-${index + 1}`,
      title: `T${index + 1} – ${defaultTitles[index] ?? 'Beispiel-Testfall'}`,
      language: languageDirection,
      variations: [
        {
          id: `${testsetName}-${index + 1}-baseline`,
          name: 'Baseline',
          technicalStatus: 'Abgeschlossen',
          summaryValues: [
            { label: 'Status', value: 'Erfolgreich verarbeitet' },
            { label: 'Latenz', value: `${620 + index * 45} ms` },
            { label: 'Accuracy', value: `${94 - index}.0` },
          ],
          repeatMeasurements: [
            {
              id: `${testsetName}-${index + 1}-r1`,
              label: 'Wiederholung 1',
              technicalStatus: 'Abgeschlossen',
              rawValues: [
                { label: 'TTFA', value: `${610 + index * 30} ms` },
                { label: 'Turn Gap', value: `${180 + index * 8} ms` },
                { label: 'Empty Output Rate', value: '0.0 %' },
              ],
            },
            {
              id: `${testsetName}-${index + 1}-r2`,
              label: 'Wiederholung 2',
              technicalStatus: 'Abgeschlossen',
              rawValues: [
                { label: 'TTFA', value: `${640 + index * 25} ms` },
                { label: 'Turn Gap', value: `${190 + index * 10} ms` },
                { label: 'Empty Output Rate', value: '0.0 %' },
              ],
            },
          ],
        },
      ],
    })),
  };
}

function buildCandidate(
  id: string,
  name: string,
  modelName: string,
  architecture: string,
  coverageSupported: number,
  coverageRequired: number,
  overallScore: number | null,
  overallScoreNote: string | undefined,
  scores: CandidateScoreSet,
  diagnosticGroups: DiagnosticGroup[],
  testsets: { name: string; languages: string[] }[],
): CandidateResult {
  return {
    id,
    name,
    modelName,
    architecture,
    coverageSupported,
    coverageRequired,
    overallScore,
    overallScoreNote,
    scores,
    diagnosticGroups,
    testsetGroups: testsets.map((testset) => buildTestsetGroup(testset.name, testset.languages)),
  };
}

export const runHistoryMockData: BenchmarkRun[] = [
  {
    id: 10,
    finishedAtLabel: '25.11.2026, 14:32',
    finishedAtDate: '2026-11-25T14:32:00',
    status: 'completed',
    testsets: ['Contact Center – General', 'Support – Billing'],
    languages: ['DE → EN', 'EN → ES', 'DE → TR', 'EN → FR'],
    candidates: [
      buildCandidate(
        'run-10-openai',
        'OpenAI',
        'GPT-Realtime-Translate',
        'Direct S2S',
        4,
        4,
        94.7,
        undefined,
        {
          accuracy: 95.1,
          criticalInfo: 96.3,
          latency: 92.0,
          robustness: 94.2,
          reliability: 95.8,
        },
        buildDiagnosticGroups(
          '672 ms',
          '842 ms',
          '190 ms',
          '0.8 %',
          '2.1 %',
          '0.3 %',
          '0.937',
          '4.6 %',
        ),
        [
          {
            name: 'Contact Center – General',
            languages: ['DE → EN', 'EN → ES', 'DE → TR'],
          },
          {
            name: 'Support – Billing',
            languages: ['DE → EN', 'EN → FR'],
          },
        ],
      ),
      buildCandidate(
        'run-10-google',
        'Google',
        'Gemini Live Translate',
        'Direct S2S',
        4,
        4,
        93.2,
        undefined,
        {
          accuracy: 94.2,
          criticalInfo: 95.0,
          latency: 91.4,
          robustness: 92.6,
          reliability: 92.1,
        },
        buildDiagnosticGroups(
          '701 ms',
          '865 ms',
          '205 ms',
          '0.9 %',
          '1.6 %',
          '0.1 %',
          '0.921',
          '5.1 %',
        ),
        [
          {
            name: 'Contact Center – General',
            languages: ['DE → EN', 'EN → ES', 'DE → TR'],
          },
          {
            name: 'Support – Billing',
            languages: ['DE → EN', 'EN → FR'],
          },
        ],
      ),
      buildCandidate(
        'run-10-microsoft',
        'Microsoft',
        'Azure Live Interpreter',
        'Direct S2S',
        3,
        4,
        null,
        'Kein Ranking-Score',
        {
          accuracy: 90.1,
          criticalInfo: 92.2,
          latency: 88.4,
          robustness: 87.9,
          reliability: 89.8,
        },
        buildDiagnosticGroups('744 ms', '918 ms', '221 ms', '1.1 %', '2.4 %', '0.5 %'),
        [
          {
            name: 'Contact Center – General',
            languages: ['DE → EN', 'EN → ES', 'DE → TR'],
          },
          {
            name: 'Support – Billing',
            languages: ['DE → EN'],
          },
        ],
      ),
      buildCandidate(
        'run-10-meta',
        'Meta',
        'SeamlessM4T Cascade',
        'Cascaded',
        4,
        4,
        89.8,
        undefined,
        {
          accuracy: 90.1,
          criticalInfo: 92.2,
          latency: 88.4,
          robustness: 87.9,
          reliability: 89.8,
        },
        buildDiagnosticGroups(
          '790 ms',
          '962 ms',
          '245 ms',
          '1.4 %',
          '2.7 %',
          '0.5 %',
          '0.901',
          '6.4 %',
        ),
        [
          {
            name: 'Contact Center – General',
            languages: ['DE → EN', 'EN → ES', 'DE → TR'],
          },
          {
            name: 'Support – Billing',
            languages: ['DE → EN', 'EN → FR'],
          },
        ],
      ),
    ],
  },
  {
    id: 9,
    finishedAtLabel: '24.11.2026, 11:04',
    finishedAtDate: '2026-11-24T11:04:00',
    status: 'failed',
    testsets: ['Support – Billing'],
    languages: ['DE → EN', 'EN → FR', 'DE → ES'],
    candidates: [
      buildCandidate(
        'run-09-openai',
        'OpenAI',
        'GPT-Realtime-Translate',
        'Direct S2S',
        3,
        3,
        92.8,
        undefined,
        {
          accuracy: 93.5,
          criticalInfo: 94.4,
          latency: 90.2,
          robustness: 91.8,
          reliability: 93.1,
        },
        buildDiagnosticGroups('688 ms', '855 ms', '199 ms', '0.7 %', '1.8 %', '0.2 %'),
        [
          {
            name: 'Support – Billing',
            languages: ['DE → EN', 'EN → FR', 'DE → ES'],
          },
        ],
      ),
      buildCandidate(
        'run-09-google',
        'Google',
        'Gemini Live Translate',
        'Direct S2S',
        3,
        3,
        91.9,
        undefined,
        {
          accuracy: 92.8,
          criticalInfo: 93.7,
          latency: 89.9,
          robustness: 90.8,
          reliability: 92.0,
        },
        buildDiagnosticGroups('709 ms', '884 ms', '210 ms', '0.9 %', '2.2 %', '0.3 %'),
        [
          {
            name: 'Support – Billing',
            languages: ['DE → EN', 'EN → FR', 'DE → ES'],
          },
        ],
      ),
      buildCandidate(
        'run-09-soniox',
        'Soniox',
        'Streaming Speech',
        'Integrated',
        2,
        3,
        null,
        'Kein Ranking-Score',
        {
          accuracy: null,
          criticalInfo: null,
          latency: null,
          robustness: null,
          reliability: null,
        },
        buildDiagnosticGroups(
          'Nicht verfügbar',
          'Nicht verfügbar',
          'Nicht verfügbar',
          'Nicht verfügbar',
          'Nicht verfügbar',
          'Nicht verfügbar',
        ),
        [
          {
            name: 'Support – Billing',
            languages: ['DE → EN', 'EN → FR'],
          },
        ],
      ),
    ],
  },
  {
    id: 8,
    finishedAtLabel: '23.11.2026, 16:20',
    finishedAtDate: '2026-11-23T16:20:00',
    status: 'completed',
    testsets: ['Contact Center – General'],
    languages: ['DE → EN', 'EN → ES', 'DE → TR'],
    candidates: [
      buildCandidate(
        'run-08-openai',
        'OpenAI',
        'GPT-Realtime-Translate',
        'Direct S2S',
        3,
        3,
        94.1,
        undefined,
        {
          accuracy: 94.8,
          criticalInfo: 95.6,
          latency: 91.2,
          robustness: 93.8,
          reliability: 95.0,
        },
        buildDiagnosticGroups('664 ms', '835 ms', '184 ms', '0.6 %', '1.7 %', '0.1 %'),
        [
          {
            name: 'Contact Center – General',
            languages: ['DE → EN', 'EN → ES', 'DE → TR'],
          },
        ],
      ),
      buildCandidate(
        'run-08-google',
        'Google',
        'Gemini Live Translate',
        'Direct S2S',
        3,
        3,
        92.7,
        undefined,
        {
          accuracy: 93.6,
          criticalInfo: 94.4,
          latency: 90.1,
          robustness: 91.6,
          reliability: 92.9,
        },
        buildDiagnosticGroups('690 ms', '860 ms', '202 ms', '0.8 %', '1.9 %', '0.2 %'),
        [
          {
            name: 'Contact Center – General',
            languages: ['DE → EN', 'EN → ES', 'DE → TR'],
          },
        ],
      ),
    ],
  },
  {
    id: 7,
    finishedAtLabel: '22.11.2026, 10:17',
    finishedAtDate: '2026-11-22T10:17:00',
    status: 'completed',
    testsets: ['General + Stress'],
    languages: ['EN → DE', 'DE → EN', 'EN → ES', 'DE → TR'],
    candidates: [
      buildCandidate(
        'run-07-meta',
        'Meta',
        'SeamlessM4T Cascade',
        'Cascaded',
        4,
        4,
        90.4,
        undefined,
        {
          accuracy: 91.1,
          criticalInfo: 92.0,
          latency: 88.1,
          robustness: 89.7,
          reliability: 90.2,
        },
        buildDiagnosticGroups('784 ms', '954 ms', '241 ms', '1.3 %', '2.5 %', '0.4 %'),
        [
          {
            name: 'General + Stress',
            languages: ['EN → DE', 'DE → EN', 'EN → ES', 'DE → TR'],
          },
        ],
      ),
      buildCandidate(
        'run-07-google',
        'Google',
        'Gemini Live Translate',
        'Direct S2S',
        4,
        4,
        92.4,
        undefined,
        {
          accuracy: 93.1,
          criticalInfo: 94.0,
          latency: 90.6,
          robustness: 91.5,
          reliability: 92.0,
        },
        buildDiagnosticGroups('707 ms', '878 ms', '206 ms', '0.8 %', '1.7 %', '0.2 %'),
        [
          {
            name: 'General + Stress',
            languages: ['EN → DE', 'DE → EN', 'EN → ES', 'DE → TR'],
          },
        ],
      ),
    ],
  },
  {
    id: 6,
    finishedAtLabel: '21.11.2026, 09:45',
    finishedAtDate: '2026-11-21T09:45:00',
    status: 'completed',
    testsets: ['Contact Center – General', 'Travel Support'],
    languages: ['DE → EN', 'EN → ES', 'EN → FR', 'DE → TR', 'EN → DE'],
    candidates: [
      buildCandidate(
        'run-06-google',
        'Google',
        'Gemini Live Translate',
        'Direct S2S',
        5,
        5,
        93.8,
        undefined,
        {
          accuracy: 94.1,
          criticalInfo: 94.9,
          latency: 91.8,
          robustness: 93.0,
          reliability: 93.3,
        },
        buildDiagnosticGroups('698 ms', '870 ms', '201 ms', '0.7 %', '1.8 %', '0.2 %'),
        [
          {
            name: 'Contact Center – General',
            languages: ['DE → EN', 'EN → ES', 'DE → TR'],
          },
          {
            name: 'Travel Support',
            languages: ['EN → FR', 'EN → DE'],
          },
        ],
      ),
      buildCandidate(
        'run-06-microsoft',
        'Microsoft',
        'Azure Live Interpreter',
        'Direct S2S',
        4,
        5,
        null,
        'Kein Ranking-Score',
        {
          accuracy: 89.6,
          criticalInfo: 90.8,
          latency: 87.9,
          robustness: 86.1,
          reliability: 88.3,
        },
        buildDiagnosticGroups('759 ms', '930 ms', '228 ms', '1.2 %', '2.6 %', '0.5 %'),
        [
          {
            name: 'Contact Center – General',
            languages: ['DE → EN', 'EN → ES', 'DE → TR'],
          },
          {
            name: 'Travel Support',
            languages: ['EN → FR'],
          },
        ],
      ),
      buildCandidate(
        'run-06-meta',
        'Meta',
        'SeamlessM4T Cascade',
        'Cascaded',
        5,
        5,
        89.5,
        undefined,
        {
          accuracy: 90.0,
          criticalInfo: 91.0,
          latency: 87.2,
          robustness: 88.8,
          reliability: 89.4,
        },
        buildDiagnosticGroups('801 ms', '980 ms', '247 ms', '1.5 %', '2.8 %', '0.6 %'),
        [
          {
            name: 'Contact Center – General',
            languages: ['DE → EN', 'EN → ES', 'DE → TR'],
          },
          {
            name: 'Travel Support',
            languages: ['EN → FR', 'EN → DE'],
          },
        ],
      ),
    ],
  },
];
