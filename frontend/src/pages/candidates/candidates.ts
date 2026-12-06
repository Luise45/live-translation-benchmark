import { Component } from '@angular/core';
import type { CandidateArchitecture, Candidate } from '../../models/candidate.model';
import { mockCandidates } from '../../mock-data/candidate.mock-data';

@Component({
  selector: 'app-candidates',
  templateUrl: './candidates.html',
  styleUrl: './candidates.scss',
})
export class Candidates {
  readonly candidates = mockCandidates;

  candidateSearchText = '';
  selectedArchitecture: CandidateArchitecture | 'all' = 'all';

  readonly architectureLabels: Record<CandidateArchitecture, string> = {
    direct_s2s: 'Direct S2S',
    full_cascade: 'Full Cascade',
    hybrid: 'Hybrid',
    opaque_integrated: 'Integrated',
  };

  readonly architectureTypes = Object.keys(
    this.architectureLabels
  ) as CandidateArchitecture[];

  get filteredCandidates(): Candidate[] {
    const searchText = this.candidateSearchText.trim().toLowerCase();

    return this.candidates.filter(candidate => {
      const matchesSearch =
        candidate.name.toLowerCase().includes(searchText) ||
        candidate.components.some((component) =>
          component.providerName.toLowerCase().includes(searchText)
        );

      const matchesArchitecture =
        this.selectedArchitecture === 'all' ||
        candidate.architecture === this.selectedArchitecture;

      return matchesSearch && matchesArchitecture;
    });
  }
}