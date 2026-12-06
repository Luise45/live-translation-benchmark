import { Component } from '@angular/core';
import { CandidateArchitecture } from '../../models/candidate.model';
import { mockCandidates } from '../../mock-data/candidate.mock-data';

@Component({
  selector: 'app-candidates',
  templateUrl: './candidates.html',
  styleUrl: './candidates.scss',
})
export class Candidates {
  readonly candidates = mockCandidates;

  readonly architectureLabels: Record<CandidateArchitecture, string> = {
    direct_s2s: 'Direct S2S',
    full_cascade: 'Full Cascade',
    hybrid: 'Hybrid',
    opaque_integrated: 'Integrated',
  };
}