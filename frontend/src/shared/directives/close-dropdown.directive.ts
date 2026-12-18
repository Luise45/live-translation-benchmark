import { Directive, ElementRef, inject } from '@angular/core';

@Directive({
  selector: 'details[appCloseDropdown]',
  host: {
    '(document:click)': 'closeOnOutsideClick($event)',
    '(keydown.escape)': 'closeOnEscape()',
  },
})
export class CloseDropdownDirective {
  private readonly dropdownElement = inject<ElementRef<HTMLDetailsElement>>(ElementRef);

  closeOnOutsideClick(event: MouseEvent): void {
    const dropdown = this.dropdownElement.nativeElement;

    if (dropdown.open && !dropdown.contains(event.target as Node)) {
      dropdown.open = false;
    }
  }

  closeOnEscape(): void {
    const dropdown = this.dropdownElement.nativeElement;

    if (dropdown.open) {
      dropdown.open = false;
      dropdown.querySelector('summary')?.focus();
    }
  }
}
