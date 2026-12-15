import { useId, useState } from 'react';
import { Check, Plus, SlidersHorizontal } from 'lucide-react';
import type { IndicatorConfig, IndicatorType } from '../types/api';
import {
  INDICATOR_PRESETS,
  getCanonicalIndicatorId,
  normalizeIndicator,
} from '../lib/indicators';

interface IndicatorsPopoverProps {
  activeIndicators: IndicatorConfig[];
  onTogglePreset: (preset: IndicatorConfig) => void;
  onAddCustom: (indicator: IndicatorConfig) => void;
  subtitle?: string;
  compact?: boolean;
  onTriggerClick?: () => void;
}

export function IndicatorsPopover({
  activeIndicators,
  onTogglePreset,
  onAddCustom,
  subtitle = 'Updates similarity weights',
  compact = false,
  onTriggerClick,
}: IndicatorsPopoverProps) {
  const popoverId = useId();
  const typeSelectId = useId();
  const periodInputId = useId();
  const anchorName = `--ind-anchor-${popoverId.replace(/[^a-zA-Z0-9_-]/g, '')}`;

  const [customType, setCustomType] = useState<IndicatorType>('sma');
  const [customPeriod, setCustomPeriod] = useState('10');

  const activeIds = new Set(activeIndicators.map((ind) => getCanonicalIndicatorId(ind)));

  const overlays = INDICATOR_PRESETS.filter((p) => p.category === 'overlay');
  const oscillators = INDICATOR_PRESETS.filter((p) => p.category === 'oscillator');

  const handleAddCustom = (e: React.FormEvent) => {
    e.preventDefault();
    const parsedPeriod = Math.max(2, Math.min(400, Math.round(Number(customPeriod) || 20)));
    let config: IndicatorConfig;

    if (customType === 'bb') {
      config = { type: 'bb', params: { period: parsedPeriod, std: 2 } };
    } else if (customType === 'macd') {
      config = { type: 'macd', params: { fast: 12, slow: 26, signal: 9 } };
    } else if (customType === 'volume') {
      config = { type: 'volume', params: { ma_period: parsedPeriod } };
    } else {
      config = { type: customType, params: { period: parsedPeriod } };
    }

    onAddCustom(normalizeIndicator(config, activeIndicators.length));
  };

  return (
    <>
      <button
        type="button"
        className={`btn-subtle${compact ? ' feed-ind-btn' : ''}${activeIndicators.length > 0 ? ' is-active' : ''}`}
        style={{ anchorName } as React.CSSProperties}
        popoverTarget={popoverId}
        data-indicators-trigger="true"
        aria-label={
          activeIndicators.length > 0
            ? `Indicators (${activeIndicators.length} active)`
            : 'Indicators'
        }
        title="Add or remove technical indicators and customize periods"
        onClick={onTriggerClick}
      >
        <SlidersHorizontal size={compact ? 14 : 15} aria-hidden="true" />
        {compact ? (
          activeIndicators.length > 0 && (
            <span className="num feed-ind-count">{activeIndicators.length}</span>
          )
        ) : (
          <span className="num">
            Indicators{activeIndicators.length > 0 ? ` (${activeIndicators.length})` : ''}
          </span>
        )}
      </button>

      <div
        id={popoverId}
        className="toolbar-popover"
        style={{ positionAnchor: anchorName } as React.CSSProperties}
        {...({ popover: 'auto' } as Record<string, string>)}
      >
        <div className="popover-header">
          <h2 className="popover-title">Technical indicators</h2>
          <span className="text-muted" style={{ fontSize: 'var(--text-sm)' }}>
            {subtitle}
          </span>
        </div>

        <div className="popover-body">
          <div>
            <p className="popover-group-title">Price overlays</p>
            <div className="preset-list">
              {overlays.map((preset) => {
                const isOn = activeIds.has(preset.id);
                return (
                  <button
                    key={preset.id}
                    type="button"
                    className="preset-row"
                    aria-pressed={isOn}
                    onClick={() =>
                      onTogglePreset({
                        id: preset.id,
                        type: preset.type,
                        params: preset.params,
                        color: preset.color,
                        label: preset.label,
                        visible: true,
                      })
                    }
                  >
                    <div className="preset-info">
                      <span
                        className="indicator-swatch"
                        style={{ backgroundColor: preset.color }}
                        aria-hidden="true"
                      />
                      <div>
                        <div className="preset-name">{preset.label}</div>
                        <div className="preset-desc">{preset.description}</div>
                      </div>
                    </div>
                    {isOn && <Check size={15} className="text-accent" aria-hidden="true" />}
                  </button>
                );
              })}
            </div>
          </div>

          <div>
            <p className="popover-group-title">Volume and oscillators</p>
            <div className="preset-list">
              {oscillators.map((preset) => {
                const isOn = activeIds.has(preset.id);
                return (
                  <button
                    key={preset.id}
                    type="button"
                    className="preset-row"
                    aria-pressed={isOn}
                    onClick={() =>
                      onTogglePreset({
                        id: preset.id,
                        type: preset.type,
                        params: preset.params,
                        color: preset.color,
                        label: preset.label,
                        visible: true,
                      })
                    }
                  >
                    <div className="preset-info">
                      <span
                        className="indicator-swatch"
                        style={{ backgroundColor: preset.color }}
                        aria-hidden="true"
                      />
                      <div>
                        <div className="preset-name">{preset.label}</div>
                        <div className="preset-desc">{preset.description}</div>
                      </div>
                    </div>
                    {isOn && <Check size={15} className="text-accent" aria-hidden="true" />}
                  </button>
                );
              })}
            </div>
          </div>

          <form className="custom-ind-form" onSubmit={handleAddCustom}>
            <div className="field-group">
              <label htmlFor={typeSelectId} className="field-label">
                Custom indicator
              </label>
              <select
                id={typeSelectId}
                className="select-input"
                value={customType}
                onChange={(e) => setCustomType(e.target.value as IndicatorType)}
              >
                <option value="sma">SMA / MA</option>
                <option value="ema">EMA</option>
                <option value="rsi">RSI</option>
                <option value="bb">Bollinger Bands</option>
              </select>
            </div>

            <div className="field-group">
              <label htmlFor={periodInputId} className="field-label">
                Period
              </label>
              <input
                id={periodInputId}
                type="number"
                min={2}
                max={400}
                className="text-input mono"
                value={customPeriod}
                onChange={(e) => setCustomPeriod(e.target.value)}
              />
            </div>

            <button type="submit" className="btn-subtle">
              <Plus size={14} aria-hidden="true" />
              <span>Add</span>
            </button>
          </form>
        </div>
      </div>
    </>
  );
}
