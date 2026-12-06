import { Candidate } from '../models/candidate.model';

export const mockCandidates: Candidate[] = [
  {
    id: 'demo-aws-cascade',
    name: 'AWS Cloud Cascade (Demo)',
    architecture: 'full_cascade',
    description: 'Beispiel einer vollständigen STT-MT-TTS-Pipeline.',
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
    name: 'Direct S2S (Demo)',
    architecture: 'direct_s2s',
    description: 'Beispiel einer direkten Audio-zu-Audio-Pipeline.',
    components: [
      {
        role: 'speech_to_speech',
        providerName: 'Beispielanbieter',
        serviceName: 'Speech-to-Speech-Modell',
      },
    ],
  },
];
