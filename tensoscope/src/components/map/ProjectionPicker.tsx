import { PROJECTION_PRESETS, type ProjectionPreset } from './projectionPresets';

interface ProjectionPickerProps {
  current: string;
  onSelect: (preset: ProjectionPreset) => void;
}

export function ProjectionPicker({ current, onSelect }: ProjectionPickerProps) {
  return (
    <div className="map-picker-pill">
      {PROJECTION_PRESETS.map((preset) => (
        <button
          key={preset.id}
          className={`map-picker-btn${preset.id === current ? ' map-picker-btn-active' : ''}`}
          onClick={() => onSelect(preset)}
        >
          {preset.label}
        </button>
      ))}
    </div>
  );
}
