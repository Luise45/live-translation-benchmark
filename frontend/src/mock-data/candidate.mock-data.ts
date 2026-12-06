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
  {
    id: 'ui-test-03',
    name: 'Test Candidate 03',
    architecture: 'direct_s2s',
    components: [
      {
        role: 'speech_to_speech',
        providerName: 'Mock Provider A',
        serviceName: 'Mock Speech Service',
      },
    ],
  },
  {
    id: 'ui-test-04',
    name: 'Test Candidate 04',
    architecture: 'full_cascade',
    components: [
      {
        role: 'speech_to_text',
        providerName: 'Mock Provider B',
        serviceName: 'Mock STT',
      },
      {
        role: 'translation',
        providerName: 'Mock Provider B',
        serviceName: 'Mock Translation',
      },
      {
        role: 'text_to_speech',
        providerName: 'Mock Provider B',
        serviceName: 'Mock TTS',
      },
    ],
  },
  {
    id: 'ui-test-05',
    name: 'Test Candidate 05',
    architecture: 'direct_s2s',
    components: [
      {
        role: 'speech_to_speech',
        providerName: 'Mock Provider C',
        serviceName: 'Mock Speech Service',
      },
    ],
  },
  {
    id: 'ui-test-06',
    name: 'Test Candidate 06',
    architecture: 'hybrid',
    components: [
      {
        role: 'speech_to_text_and_translation',
        providerName: 'Mock Provider D',
        serviceName: 'Mock Transcription and Translation',
      },
      {
        role: 'text_to_speech',
        providerName: 'Mock Provider D',
        serviceName: 'Mock TTS',
      },
    ],
  },
  {
    id: 'ui-test-07',
    name: 'Test Candidate 07',
    architecture: 'opaque_integrated',
    components: [
      {
        role: 'speech_to_speech',
        providerName: 'Mock Provider E',
        serviceName: 'Mock Integrated Speech Service',
      },
    ],
  },
  {
    id: 'ui-test-08',
    name: 'Test Candidate 08',
    architecture: 'full_cascade',
    components: [
      {
        role: 'speech_to_text',
        providerName: 'Mock Provider F',
        serviceName: 'Mock STT',
      },
      {
        role: 'translation',
        providerName: 'Mock Provider F',
        serviceName: 'Mock Translation',
      },
      {
        role: 'text_to_speech',
        providerName: 'Mock Provider F',
        serviceName: 'Mock TTS',
      },
    ],
  },
  {
    id: 'ui-test-09',
    name: 'Test Candidate 09',
    architecture: 'direct_s2s',
    components: [
      {
        role: 'speech_to_speech',
        providerName: 'Mock Provider G',
        serviceName: 'Mock Speech Service',
      },
    ],
  },
  {
    id: 'ui-test-10',
    name: 'Test Candidate 10',
    architecture: 'full_cascade',
    components: [
      {
        role: 'speech_to_text',
        providerName: 'Mock Provider H',
        serviceName: 'Mock STT',
      },
      {
        role: 'translation',
        providerName: 'Mock Provider H',
        serviceName: 'Mock Translation',
      },
      {
        role: 'text_to_speech',
        providerName: 'Mock Provider H',
        serviceName: 'Mock TTS',
      },
    ],
  },
  {
    id: 'ui-test-11',
    name: 'Test Candidate 11',
    architecture: 'hybrid',
    components: [
      {
        role: 'speech_to_text_and_translation',
        providerName: 'Mock Provider I',
        serviceName: 'Mock Transcription and Translation',
      },
      {
        role: 'text_to_speech',
        providerName: 'Mock Provider I',
        serviceName: 'Mock TTS',
      },
    ],
  },
  {
    id: 'ui-test-12',
    name: 'Test Candidate 12',
    architecture: 'direct_s2s',
    components: [
      {
        role: 'speech_to_speech',
        providerName: 'Mock Provider J',
        serviceName: 'Mock Speech Service',
      },
    ],
  },
];
