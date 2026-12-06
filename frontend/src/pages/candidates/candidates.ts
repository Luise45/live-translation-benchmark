import { Component } from '@angular/core';
import type { CandidateArchitecture, Candidate } from '../../models/candidate.model';
import { mockCandidates } from '../../mock-data/candidate.mock-data';

type CandidateView = 'carousel' | 'grid';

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

  candidateView: CandidateView = 'carousel';

  readonly carouselVisibleCount = 4;
  carouselStartIndex = 0;

  readonly gridCandidatesPerPage = 12;
  currentGridPage = 1;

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

  get visibleCandidates(): Candidate[] {
    if (this.candidateView === 'carousel') {
      return this.filteredCandidates.slice(
        this.carouselStartIndex,
        this.carouselStartIndex + this.carouselVisibleCount
      );
    }

    const firstCandidateIndex =
      (this.currentGridPage - 1) * this.gridCandidatesPerPage;

    return this.filteredCandidates.slice(
      firstCandidateIndex,
      firstCandidateIndex + this.gridCandidatesPerPage
    );
  }

  get gridPageCount(): number {
    return Math.max(
      1,
      Math.ceil(this.filteredCandidates.length / this.gridCandidatesPerPage)
    );
  }

  get canMoveCarouselBack(): boolean {
    return this.carouselStartIndex > 0;
  }

  get canMoveCarouselForward(): boolean {
    return (
      this.carouselStartIndex + this.carouselVisibleCount <
      this.filteredCandidates.length
    );
  }

  updateCandidateSearch(searchText: string): void {
    this.candidateSearchText = searchText;
    this.resetCandidateNavigation();
  }

  updateArchitectureFilter(
    architecture: CandidateArchitecture | 'all'
  ): void {
    this.selectedArchitecture = architecture;
    this.resetCandidateNavigation();
  }

  changeCandidateView(selectedView: CandidateView): void {
    this.candidateView = selectedView;
    this.resetCandidateNavigation();
  }

  resetCandidateNavigation(): void {
    this.carouselStartIndex = 0;
    this.currentGridPage = 1;
  }

  moveCarousel(direction: -1 | 1): void {
    const lastPossibleStartIndex = Math.max(
      0,
      this.filteredCandidates.length - this.carouselVisibleCount
    );

    const nextStartIndex = this.carouselStartIndex + direction;

    this.carouselStartIndex = Math.max(
      0,
      Math.min(nextStartIndex, lastPossibleStartIndex)
    );
  }

  changeGridPage(direction: -1 | 1): void {
    const nextPage = this.currentGridPage + direction;

    this.currentGridPage = Math.max(
      1,
      Math.min(nextPage, this.gridPageCount)
    );
  }
}