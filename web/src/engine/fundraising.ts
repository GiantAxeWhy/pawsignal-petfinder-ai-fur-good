// Empathy-Matched PetFinder Rescue Catalog + Unit Economics Engine.
// Loads /data/shelter_catalog.json exported from Notebook 03 (PetFinder official starter data).

import type { UnifiedStateKey } from "./fusion";

export interface ShelterPet {
  pet_id: string;
  species: "cat" | "dog";
  name: string;
  age_months: number;
  health_code: number;
  medical_gap: number;
  urgency_score: number;
  recommended_rm: number;
  need_label: string;
  snippet: string;
}

const FALLBACK_CATALOG: ShelterPet[] = [
  {
    pet_id: "PF-CAT-01",
    species: "cat",
    name: "Milo (Senior Tabby)",
    age_months: 64,
    health_code: 2,
    medical_gap: 2,
    urgency_score: 0.91,
    recommended_rm: 15,
    need_label: "Emergency Vet Care Fund",
    snippet: "Rescued near Klang wet market with mild respiratory infection; gentle once settled in a quiet foster room.",
  },
  {
    pet_id: "PF-CAT-02",
    species: "cat",
    name: "Kopi (Shy Calico)",
    age_months: 30,
    health_code: 1,
    medical_gap: 3,
    urgency_score: 0.84,
    recommended_rm: 10,
    need_label: "Vaccination & Sterilization Pack",
    snippet: "Still nervous around loud sounds after street rescue; needs TNR sterilization and calming wet meals.",
  },
  {
    pet_id: "PF-DOG-01",
    species: "dog",
    name: "Biscuit (Kampung Mixed)",
    age_months: 54,
    health_code: 2,
    medical_gap: 2,
    urgency_score: 0.93,
    recommended_rm: 15,
    need_label: "Emergency Vet Care Fund",
    snippet: "Older mixed-breed boy waiting over 100 days at Selangor shelter; recovering from minor paw injury.",
  },
  {
    pet_id: "PF-DOG-02",
    species: "dog",
    name: "Nutmeg (Gentle Pup)",
    age_months: 18,
    health_code: 1,
    medical_gap: 2,
    urgency_score: 0.82,
    recommended_rm: 10,
    need_label: "Vaccination & Sterilization Pack",
    snippet: "Playful young dog who loves company; fundraising for full vaccine booster and nutritious kibble.",
  },
];

let cachedCatalog: ShelterPet[] | null = null;

export async function loadShelterCatalog(): Promise<ShelterPet[]> {
  if (cachedCatalog) return cachedCatalog;
  try {
    const res = await fetch(`${import.meta.env.BASE_URL}data/shelter_catalog.json`);
    if (res.ok) {
      const data = (await res.json()) as ShelterPet[];
      if (Array.isArray(data) && data.length > 0) {
        cachedCatalog = data;
        return cachedCatalog;
      }
    }
  } catch {
    /* use fallback */
  }
  cachedCatalog = FALLBACK_CATALOG;
  return cachedCatalog;
}

export function pickEmpathyMatch(
  catalog: ShelterPet[],
  species: "cat" | "dog" | "unknown",
  state: UnifiedStateKey
): ShelterPet {
  const targetSpecies = species === "unknown" ? "cat" : species;
  const sameSpecies = catalog.filter((p) => p.species === targetSpecies);
  const pool = sameSpecies.length > 0 ? sameSpecies : catalog;

  // Match stress/discomfort states to injured/high-medical-need rescues for highest empathy alignment
  if (state === "agitated_discomfort" || state === "alert_anxious") {
    const injured = pool.filter((p) => p.health_code >= 2);
    if (injured.length > 0) return injured[Math.floor(Math.random() * Math.min(8, injured.length))];
  }
  return pool[Math.floor(Math.random() * Math.min(12, pool.length))];
}

export interface SponsorMission {
  sponsor: string;
  title: string;
  prompt: string;
  matchRm: number;
  options: string[];
  correctIdx: number;
}

export function getSponsorMission(state: UnifiedStateKey, species: "cat" | "dog" | "unknown"): SponsorMission {
  const sp = species === "dog" ? "dog" : "cat";
  if (state === "alert_anxious" || state === "agitated_discomfort") {
    return {
      sponsor: "PawsCare Malaysia (Simulated Brand Partner)",
      title: "Unlock RM 1.50 sponsor match with a 10-second welfare check",
      prompt: `When a ${sp} shows ears pinned back or sharp alert vocalizations, what is the safest first step?`,
      matchRm: 1.5,
      options: [
        "Give quiet space, lower eye level, and avoid sudden grabbing",
        "Pick them up tightly right away to force calm",
        "Play loud clapping sounds to distract them",
      ],
      correctIdx: 0,
    };
  }
  return {
    sponsor: "NutriBowl Rescue Fund (Simulated Brand Partner)",
    title: "Unlock RM 1.50 sponsor match with a 10-second care tip",
    prompt: `Which photo adjustment most reliably boosts PetFinder.my shelter ${sp} engagement & donations?`,
    matchRm: 1.5,
    options: [
      "Clear focus on eyes & face in even natural daylight",
      "Adding heavy text collage borders over the photo",
      "Taking a dim far-away shot from behind cage bars",
    ],
    correctIdx: 0,
  };
}
