export interface ProjectionPreset {
  id: string;
  label: string;
  type: 'mercator' | 'globe';
  center: [number, number];
  zoom: number;
}

export const PROJECTION_PRESETS: ProjectionPreset[] = [
  { id: 'globe', label: 'Globe', type: 'globe',    center: [0, 20], zoom: 1.5 },
  { id: 'flat',  label: 'Flat',  type: 'mercator', center: [0, 20], zoom: 1.5 },
];
