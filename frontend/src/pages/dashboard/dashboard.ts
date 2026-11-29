import { CommonModule } from '@angular/common';
import { Component } from '@angular/core';
import { RouterLink } from '@angular/router';
import { runHistoryMockData } from '../../mock-data/run-history.mock-data';
import type { BenchmarkRun, RunStatus } from '../../models/run-history.model';

@Component({
  selector: 'app-dashboard',
  imports: [CommonModule, RouterLink],
  templateUrl: './dashboard.html',
  styleUrl: './dashboard.scss',
})
export class Dashboard {
  readonly recentBenchmarkRuns: BenchmarkRun[] = [...runHistoryMockData]
    .sort(
      (firstRun, secondRun) =>
        new Date(secondRun.finishedAtDate).getTime() - new Date(firstRun.finishedAtDate).getTime(),
    )
    .slice(0, 4);

  formatRunNumber(runId: number): string {
    return `#${runId.toString().padStart(4, '0')}`;
  }

  getStatusLabel(status: RunStatus): string {
    return status === 'completed' ? 'Abgeschlossen' : 'Fehlgeschlagen';
  }

  getCandidateNames(benchmarkRun: BenchmarkRun): string[] {
    return benchmarkRun.candidates.map((candidate) => candidate.name);
  }
}
