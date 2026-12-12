import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ActivatedRoute } from '@angular/router';
import { of } from 'rxjs';
import { Runs } from './runs';

describe('Runs', () => {
  let component: Runs;
  let fixture: ComponentFixture<Runs>;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [Runs],
      providers: [
        {
          provide: ActivatedRoute,
          useValue: {
            queryParamMap: of(new Map()),
            snapshot: { queryParamMap: new Map() },
          },
        },
      ],
    }).compileComponents();

    fixture = TestBed.createComponent(Runs);
    component = fixture.componentInstance;
    await fixture.whenStable();
  });

  it('should create', () => {
    expect(component).toBeTruthy();
  });
});
