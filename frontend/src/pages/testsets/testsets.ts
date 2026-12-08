import { Component } from '@angular/core';

type CustomerLanguage =
  | 'Arabisch'
  | 'Bengalisch'
  | 'Estnisch'
  | 'Englisch'
  | 'Spanisch'
  | 'Französisch'
  | 'Russisch'
  | 'Türkisch';

type AudioVariation = {
  name: string;
  condition?: string;
  filePath: string;
};

type TestDialog = {
  id: string;
  title: string;
  description: string;
  evaluationFocus: string;
  germanDialogue: string;
  recordings: Partial<Record<CustomerLanguage, AudioVariation[]>>;
};

function originalRecording(filePath: string): AudioVariation[] {
  return [{ name: 'Originalaufnahme', filePath }];
}

@Component({
  selector: 'app-testsets',
  templateUrl: './testsets.html',
  styleUrl: './testsets.scss',
})
export class Testsets {
  readonly customerLanguages: CustomerLanguage[] = [
    'Arabisch',
    'Bengalisch',
    'Estnisch',
    'Englisch',
    'Spanisch',
    'Französisch',
    'Russisch',
    'Türkisch',
  ];

  readonly dialogs: TestDialog[] = [
    {
      id: 'D01',
      title: 'Höhere Mobilfunkrechnung nach Rabattende',
      description:
        'Eine Kundin entdeckt einen höheren Rechnungsbetrag. Sie vermutet eine ungewollte Tarifänderung und möchte verstehen, weshalb sie mehr bezahlen soll.',
      evaluationFocus:
        'Vertragsdaten, Tarifbezeichnung, Beträge, Datumsangaben, Rückfragen und Verneinungen',
      germanDialogue: `Kundin:
Guten Tag. Ich schaue gerade auf meine Handyrechnung. Diesen Monat sind es fünf Euro mehr als sonst. Ich habe aber nichts dazugebucht. Können Sie mal nachsehen, woher das kommt?

Agent:
Ja, ich sehe mir die Rechnung an. Wie ist Ihr Name, und haben Sie Ihre Vertragsnummer zur Hand? Nennen Sie mir bitte auch die Anschrift, unter der der Vertrag läuft.

Kundin:
Laura Neumann. Die Vertragsnummer ist fünf, acht, drei, eins, sieben, vier. Die Adresse ist Gartenstraße achtzehn in Hannover, Postleitzahl drei, null, eins, fünf, neun.

Agent:
Danke, Frau Neumann. Ich habe den Vertrag geöffnet. Sie haben den Tarif Mobil Flex zwanzig mit zwanzig Gigabyte. Geht es um die Novemberrechnung über vierundzwanzig Euro neunzig?

Kundin:
Ja, genau. Bisher waren es neunzehn Euro neunzig. Ich dachte schon, ich hätte aus Versehen in der App irgendetwas umgestellt. Aber eigentlich habe ich da nur nach meinem Datenvolumen geschaut.

Agent:
Ein Tarifwechsel ist hier nicht eingetragen. Ihr Vertrag läuft seit dem ersten November zweitausendfünfundzwanzig. Für die ersten zwölf Monate gab es fünf Euro Rabatt. Der ist am einunddreißigsten Oktober zweitausendsechsundzwanzig ausgelaufen. Deshalb steht jetzt der reguläre Preis auf der Rechnung.

Kundin:
Ach, das war nur für ein Jahr. Das hatte ich nicht mehr im Kopf. Die zwanzig Gigabyte habe ich aber weiterhin? Und die Laufzeit fängt jetzt nicht wieder von vorne an?

Agent:
Die zwanzig Gigabyte bleiben, und die Laufzeit beginnt nicht neu. Geändert hat sich nur der Preis durch das Rabattende. Ich kann Ihnen die Übersicht dazu noch einmal schicken.

Kundin:
Ja, bitte per E-Mail. Dann lese ich mir das in Ruhe durch. Heute möchte ich erst einmal nichts ändern und auch nicht kündigen. Mir ging es nur darum, die Rechnung zu verstehen.

Agent:
In Ordnung. Ich schicke die Übersicht an die hinterlegte E-Mail-Adresse. Ich nehme keine Tarifänderung und keine Kündigung auf. Vielen Dank für Ihren Anruf, Frau Neumann. Auf Wiederhören.`,
      recordings: {
        Arabisch: originalRecording('/audio/dialog1/b1arab.wav'),
        Bengalisch: originalRecording('/audio/dialog1/b1bengalisch.wav'),
        Estnisch: originalRecording('/audio/dialog1/b1eest.wav'),
        Englisch: originalRecording('/audio/dialog1/b1eng.wav'),
        Spanisch: originalRecording('/audio/dialog1/b1esp.wav'),
        Französisch: originalRecording('/audio/dialog1/b1french.wav'),
        Russisch: originalRecording('/audio/dialog1/b1rus.wav'),
        Türkisch: originalRecording('/audio/dialog1/b1turk.wav'),
      },
    },
    {
      id: 'D02',
      title: 'Doppelte Kreditrate und neue Bankverbindung',
      description:
        'Ein Kunde sieht zwei Abbuchungen seiner Kreditrate. Während der Klärung spricht er zusätzlich einen Kontowechsel an.',
      evaluationFocus:
        'Zahlenkorrektur, IBAN, Beträge, Datumsangaben, Themenwechsel und Bearbeitungsstatus',
      germanDialogue: `Kunde:
Guten Tag. Bei mir ist die Kreditrate zweimal abgebucht worden. Einmal am Montag und dann am Dienstag noch einmal, genau derselbe Betrag. Können Sie prüfen, was da passiert ist?

Agentin:
Ich sehe nach. Wie heißen Sie, und welche Vertragsnummer steht auf Ihren Unterlagen?

Kunde:
Daniel Richter. Die Nummer ist sieben, vier, sechs, zwei, acht, eins. Der Vertrag läuft auf die Blumenstraße neun in Köln, falls Sie die Adresse brauchen.

Agentin:
Unter sieben, vier, sechs, zwei, acht, eins finde ich keinen passenden Vertrag. Können Sie die Nummer bitte noch einmal mit Ihren Unterlagen vergleichen?

Kunde:
Ach ja, die letzten beiden Ziffern habe ich vertauscht. Am Ende steht eins, acht. Also noch einmal ganz: sieben, vier, sechs, zwei, eins, acht.

Agentin:
Jetzt passt es. Ich sehe zwei Abbuchungen über jeweils hundertneunundachtzig Euro fünfzig, am neunten und am zehnten November zweitausendsechsundzwanzig. Ich gebe das zur Prüfung an die Zahlungsabteilung. Warum die Rate zweimal eingezogen wurde, kann ich hier noch nicht erkennen.

Kunde:
Ja, bitte. Das Geld fehlt mir jetzt natürlich. Und noch etwas: Ich wechsle gerade die Bank. Die nächsten Raten sollen vom neuen Konto abgehen. Können Sie die Bankverbindung gleich mit aufnehmen?

Agentin:
Ich kann die neue IBAN für den Änderungsauftrag aufnehmen. Für die Umstellung brauchen wir anschließend noch Ihre Bestätigung. Bis dahin bleibt das bisherige Konto für den Einzug hinterlegt. Nennen Sie mir die IBAN bitte in kleinen Gruppen.

Kunde:
D E, null null, vier acht zwei sechs, eins neun drei sieben, null fünf sechs zwei, acht vier eins neun, sieben drei. Das alte Konto ist noch offen. Aber bitte kümmern Sie sich zuerst um die doppelte Rate. Bekomme ich dazu eine Rückmeldung?

Agentin:
Ja. Die doppelte Abbuchung lasse ich prüfen, und Sie erhalten dazu eine Rückmeldung. Eine Erstattung kann ich Ihnen heute noch nicht zusagen. Die neue IBAN habe ich für den Änderungsauftrag aufgenommen; die Bestätigung zur Kontoumstellung steht noch aus.`,
      recordings: {
        Arabisch: originalRecording('/audio/dialog2/b2arab.wav'),
        Bengalisch: originalRecording('/audio/dialog2/b2bengalisch.wav'),
        Estnisch: originalRecording('/audio/dialog2/b2eest.wav'),
        Englisch: originalRecording('/audio/dialog2/b2eng.wav'),
        Spanisch: originalRecording('/audio/dialog2/b2es.wav'),
        Französisch: originalRecording('/audio/dialog2/b2french.wav'),
        Russisch: originalRecording('/audio/dialog2/b2rus.wav'),
      },
    },
  ];

selectedDialog: TestDialog = this.dialogs[0];
selectedCustomerLanguage: CustomerLanguage = 'Englisch';

readonly failedAudioPaths = new Set<string>();

  get selectedAudioVariations(): AudioVariation[] {
    return (
      this.selectedDialog.recordings[this.selectedCustomerLanguage] ?? []
    );
  }

  selectDialog(dialog: TestDialog): void {
  this.selectedDialog = dialog;
  }

  selectCustomerLanguage(language: CustomerLanguage): void {
    this.selectedCustomerLanguage = language;
  }

  markAudioAsFailed(filePath: string): void {
    this.failedAudioPaths.add(filePath);
  }
}
