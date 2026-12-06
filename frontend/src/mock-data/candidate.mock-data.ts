import { Candidate } from '../models/candidate.model';

export const mockCandidates: Candidate[] = [
  {
    id: 'demo-aws-cascade',
    name: 'AWS Cloud Cascade',
    architecture: 'full_cascade',
    components: [
      {
        role: 'speech_to_text',
        providerName: 'AWS',
        serviceName: 'Amazon Transcribe',
      },
      {
        role: 'translation',
        providerName: 'AWS',
        serviceName: 'Amazon Translate',
      },
      {
        role: 'text_to_speech',
        providerName: 'AWS',
        serviceName: 'Amazon Polly',
      },
    ],
  },
  {
    id: 'demo-direct-s2s',
    name: 'Direct S2S',
    architecture: 'direct_s2s',
    components: [
      {
        role: 'speech_to_speech',
        providerName: 'Beispielanbieter',
        serviceName: 'Speech-to-Speech-Modell',
      },
    ],
  },
];
