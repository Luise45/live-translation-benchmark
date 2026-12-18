import { CommonModule } from '@angular/common';
import { Component, ElementRef, inject, OnInit, ViewChild } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { ActivatedRoute } from '@angular/router';
import { runHistoryMockData } from '../../mock-data/run-history.mock-data';
import type {
  AdvancedFilters,
  BenchmarkRun,
  CandidateResult,
  DetailsTab,
  PeriodOption,
  RunStatus,
  SortOrder,
} from '../../models/run-history.model';
import { CloseDropdownDirective } from '../../shared/directives/close-dropdown.directive';

@Component({
  selector: 'app-run-history',
  standalone: true,
  imports: [CommonModule, FormsModule, CloseDropdownDirective],
  templateUrl: './run-history.html',
  styleUrl: './run-history.scss',
})
export class RunHistory implements OnInit {
  private readonly activatedRoute = inject(ActivatedRoute, { optional: true });

  @ViewChild('detailSection')
  detailSection?: ElementRef<HTMLElement>;

  @ViewChild('historyAccordion')
  historyAccordion?: ElementRef<HTMLDetailsElement>;

  readonly runs = runHistoryMockData;
  readonly entriesPerPageOptions = [5, 10, 20];

  searchText = '';
  currentPage = 1;
  entriesPerPage = 5;

  isFilterPanelOpen = false;

  appliedFilters: AdvancedFilters = this.createDefaultFilters();
  draftFilters: AdvancedFilters = this.createDefaultFilters();

  expandedRunId: number | null = null;
  activeDetailsTab: DetailsTab = 'overview';
  selectedCandidateId: string | null = null;

  readonly filterReferenceDate = new Date('2026-11-25T23:59:59');

  ngOnInit(): void {
    const requestedRunId = Number(this.activatedRoute?.snapshot.queryParamMap.get('runId'));

    if (Number.isInteger(requestedRunId) && this.runs.some((run) => run.id === requestedRunId)) {
      this.toggleRunDetails(requestedRunId);
    }
  }

  setHistoryExpanded(isExpanded: boolean): void {
    if (this.historyAccordion) {
      this.historyAccordion.nativeElement.open = isExpanded;
    }
  }

  createDefaultFilters(): AdvancedFilters {
    return {
      sortOrder: 'descending',
      statuses: [],
      period: 'all',
      customStart: '',
      customEnd: '',
    };
  }

  cloneFilters(filters: AdvancedFilters): AdvancedFilters {
    return {
      sortOrder: filters.sortOrder,
      statuses: [...filters.statuses],
      period: filters.period,
      customStart: filters.customStart,
      customEnd: filters.customEnd,
    };
  }

  get filteredRuns(): BenchmarkRun[] {
    const normalizedSearchText = this.searchText.trim().toLowerCase();

    let result = [...this.runs];

    if (normalizedSearchText) {
      result = result.filter((run) => {
        const searchableValues = [
          this.formatRunId(run.id),
          run.finishedAtLabel,
          this.getStatusLabel(run.status),
          ...run.testsets,
          ...run.languages,
          ...run.candidates.map((candidate) => candidate.name),
          ...run.candidates.map((candidate) => candidate.modelName),
        ]
          .join(' ')
          .toLowerCase();

        return searchableValues.includes(normalizedSearchText);
      });
    }

    if (this.appliedFilters.statuses.length > 0) {
      result = result.filter((run) => this.appliedFilters.statuses.includes(run.status));
    }

    result = result.filter((run) => this.matchesPeriodFilter(run));

    result.sort((firstRun, secondRun) => {
      if (this.appliedFilters.sortOrder === 'descending') {
        return secondRun.id - firstRun.id;
      }

      return firstRun.id - secondRun.id;
    });

    return result;
  }

  get totalPageCount(): number {
    return Math.max(1, Math.ceil(this.filteredRuns.length / this.entriesPerPage));
  }

  get visibleRuns(): BenchmarkRun[] {
    const firstIndex = (this.currentPage - 1) * this.entriesPerPage;

    return this.filteredRuns.slice(firstIndex, firstIndex + this.entriesPerPage);
  }

  get pageNumbers(): number[] {
    return Array.from({ length: this.totalPageCount }, (_, index) => index + 1);
  }

  get selectedRun(): BenchmarkRun | null {
    if (this.expandedRunId === null) {
      return null;
    }

    return (
      this.filteredRuns.find((run) => run.id === this.expandedRunId) ??
      this.runs.find((run) => run.id === this.expandedRunId) ??
      null
    );
  }

  get selectedDetailsCandidate(): CandidateResult | null {
    if (!this.selectedRun || !this.selectedCandidateId) {
      return null;
    }

    return (
      this.selectedRun.candidates.find((candidate) => candidate.id === this.selectedCandidateId) ??
      null
    );
  }

  updateSearch(searchText: string): void {
    this.searchText = searchText;
    this.currentPage = 1;
    this.closeRunDetails();
  }

  openFilterPanel(): void {
    this.draftFilters = this.cloneFilters(this.appliedFilters);
    this.isFilterPanelOpen = true;
  }

  closeFilterPanel(): void {
    this.isFilterPanelOpen = false;
    this.draftFilters = this.cloneFilters(this.appliedFilters);
  }

  applyFilters(): void {
    this.appliedFilters = this.cloneFilters(this.draftFilters);
    this.isFilterPanelOpen = false;
    this.currentPage = 1;
    this.closeRunDetails();
  }

  resetAllFilters(): void {
    this.searchText = '';
    this.appliedFilters = this.createDefaultFilters();
    this.draftFilters = this.createDefaultFilters();
    this.currentPage = 1;
    this.isFilterPanelOpen = false;
    this.closeRunDetails();
  }

  selectDraftSortOrder(sortOrder: SortOrder): void {
    this.draftFilters.sortOrder = sortOrder;
  }

  isDraftSortOrderSelected(sortOrder: SortOrder): boolean {
    return this.draftFilters.sortOrder === sortOrder;
  }

  toggleDraftStatus(status: RunStatus): void {
    if (this.draftFilters.statuses.includes(status)) {
      this.draftFilters.statuses = this.draftFilters.statuses.filter(
        (selectedStatus) => selectedStatus !== status,
      );
      return;
    }

    this.draftFilters.statuses = [...this.draftFilters.statuses, status];
  }

  isDraftStatusSelected(status: RunStatus): boolean {
    return this.draftFilters.statuses.includes(status);
  }

  selectDraftPeriod(period: PeriodOption): void {
    this.draftFilters.period = period;

    if (period !== 'custom') {
      this.draftFilters.customStart = '';
      this.draftFilters.customEnd = '';
    }
  }

  isDraftPeriodSelected(period: PeriodOption): boolean {
    return this.draftFilters.period === period;
  }

  matchesPeriodFilter(run: BenchmarkRun): boolean {
    const runDate = new Date(run.finishedAtDate);

    if (this.appliedFilters.period === 'all') {
      return true;
    }

    if (this.appliedFilters.period === '7-days') {
      const sevenDaysAgo = new Date(this.filterReferenceDate);
      sevenDaysAgo.setDate(sevenDaysAgo.getDate() - 7);

      return runDate >= sevenDaysAgo && runDate <= this.filterReferenceDate;
    }

    if (this.appliedFilters.period === '30-days') {
      const thirtyDaysAgo = new Date(this.filterReferenceDate);
      thirtyDaysAgo.setDate(thirtyDaysAgo.getDate() - 30);

      return runDate >= thirtyDaysAgo && runDate <= this.filterReferenceDate;
    }

    if (
      this.appliedFilters.period === 'custom' &&
      this.appliedFilters.customStart &&
      this.appliedFilters.customEnd
    ) {
      const startDate = new Date(`${this.appliedFilters.customStart}T00:00:00`);
      const endDate = new Date(`${this.appliedFilters.customEnd}T23:59:59`);

      return runDate >= startDate && runDate <= endDate;
    }

    return true;
  }

  toggleRunDetails(runId: number): void {
    if (this.expandedRunId === runId) {
      this.closeRunDetails();
      return;
    }

    this.expandedRunId = runId;
    this.activeDetailsTab = 'overview';

    const selectedRun = this.runs.find((run) => run.id === runId);
    this.selectedCandidateId = selectedRun?.candidates[0]?.id ?? null;

    setTimeout(() => {
      this.detailSection?.nativeElement.scrollIntoView({
        behavior: 'smooth',
        block: 'start',
      });
    });
  }

  closeRunDetails(): void {
    this.expandedRunId = null;
    this.selectedCandidateId = null;
  }

  selectDetailsTab(tab: DetailsTab): void {
    this.activeDetailsTab = tab;
  }

  selectCandidate(candidateId: string): void {
    this.selectedCandidateId = candidateId;
  }

  isCandidateSelected(candidateId: string): boolean {
    return this.selectedCandidateId === candidateId;
  }

  selectPage(pageNumber: number): void {
    if (pageNumber < 1 || pageNumber > this.totalPageCount) {
      return;
    }

    this.currentPage = pageNumber;
    this.closeRunDetails();
  }

  goToPreviousPage(): void {
    this.selectPage(this.currentPage - 1);
  }

  goToNextPage(): void {
    this.selectPage(this.currentPage + 1);
  }

  updateEntriesPerPage(entriesPerPageValue: string): void {
    this.entriesPerPage = Number(entriesPerPageValue);
    this.currentPage = 1;
    this.closeRunDetails();
  }

  formatRunId(runId: number): string {
    return `#${runId.toString().padStart(4, '0')}`;
  }

  getStatusLabel(status: RunStatus): string {
    return status === 'completed' ? 'Abgeschlossen' : 'Fehlgeschlagen';
  }

  getStatusClass(status: RunStatus): string {
    return status === 'completed' ? 'status-pill-completed' : 'status-pill-failed';
  }

  getStatusIconPath(status: RunStatus): string {
    if (status === 'completed') {
      return 'M12 2.75a9.25 9.25 0 1 0 0 18.5a9.25 9.25 0 0 0 0-18.5Zm4.21 6.96-4.84 5.08a.75.75 0 0 1-1.08.02l-2.52-2.45a.75.75 0 0 1 1.05-1.08l1.98 1.92l4.31-4.52a.75.75 0 0 1 1.1 1.03Z';
    }

    return 'M12 2.75a9.25 9.25 0 1 0 0 18.5a9.25 9.25 0 0 0 0-18.5Zm-3.22 5.97a.75.75 0 0 1 1.06 0L12 10.88l2.16-2.16a.75.75 0 1 1 1.06 1.06L13.06 12l2.16 2.16a.75.75 0 1 1-1.06 1.06L12 13.06l-2.16 2.16a.75.75 0 1 1-1.06-1.06L10.94 12L8.78 9.78a.75.75 0 0 1 0-1.06Z';
  }

  getVisibleTestsets(testsets: string[]): string[] {
    return testsets.slice(0, 1);
  }

  getHiddenTestsets(testsets: string[]): string[] {
    return testsets.slice(1);
  }

  getVisibleLanguages(languages: string[]): string[] {
    return languages.slice(0, 2);
  }

  getHiddenLanguages(languages: string[]): string[] {
    return languages.slice(2);
  }

  getVisibleCandidateNames(run: BenchmarkRun): string[] {
    return run.candidates.map((candidate) => candidate.name).slice(0, 2);
  }

  getHiddenCandidateNames(run: BenchmarkRun): string[] {
    return run.candidates.map((candidate) => candidate.name).slice(2);
  }

  getCoverageLabel(candidate: CandidateResult): string {
    return `${candidate.coverageSupported}/${candidate.coverageRequired}`;
  }

  getMetricValue(value: number | null): string {
    return value === null ? '–' : value.toFixed(1);
  }

  trackRunById(_: number, run: BenchmarkRun): number {
    return run.id;
  }

  trackCandidateById(_: number, candidate: CandidateResult): string {
    return candidate.id;
  }

  trackPageByNumber(_: number, pageNumber: number): number {
    return pageNumber;
  }
}
