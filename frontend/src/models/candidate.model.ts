
export type CandidateArchitecture =
  | 'direct_s2s'
  | 'full_cascade'
  | 'hybrid'
  | 'opaque_integrated';

export type CandidateComponentRole =
  | 'speech_to_speech'
  | 'speech_to_text'
  | 'translation'
  | 'text_to_speech'
  | 'speech_to_text_and_translation';

// einzelne komponente einer pipeline
export interface CandidateComponent {
  role: CandidateComponentRole;
  providerName: string;
  serviceName: string;
  documentationUrl?: string;
}

export interface LanguageDirection {
  sourceLanguageCode: string;
  targetLanguageCode: string;
}

// vollständige pipeline
export interface Candidate {
  id: string;
  name: string;
  architecture: CandidateArchitecture;
  components: CandidateComponent[];
  description?: string;
  declaredLanguageDirections?: LanguageDirection[];
}
