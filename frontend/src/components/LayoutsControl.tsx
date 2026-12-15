import { useEffect, useId, useRef, useState } from 'react';
import { Bookmark, Check, Layers, Trash2, X } from 'lucide-react';
import type { ChartLayout, IndicatorConfig, Timeframe } from '../types/api';
import { getIndicatorLabel } from '../lib/indicators';

interface LayoutsControlProps {
  layouts: ChartLayout[];
  activeLayoutId: string | null;
  currentTimeframe: Timeframe;
  activeIndicators: IndicatorConfig[];
  onApplyLayout: (layout: ChartLayout) => void;
  onSaveLayout: (name: string) => Promise<void>;
  onDeleteLayout: (id: string) => Promise<void>;
}

export function LayoutsControl({
  layouts,
  activeLayoutId,
  currentTimeframe,
  activeIndicators,
  onApplyLayout,
  onSaveLayout,
  onDeleteLayout,
}: LayoutsControlProps) {
  const popoverId = useId();
  const dialogTitleId = useId();
  const nameInputId = useId();
  const anchorName = `--lay-anchor-${popoverId.replace(/[^a-zA-Z0-9_-]/g, '')}`;
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const popoverRef = useRef<HTMLDivElement | null>(null);

  const [saveOpen, setSaveOpen] = useState(false);
  const [layoutName, setLayoutName] = useState('');
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (saveOpen) {
      if (!dialog.open) dialog.showModal();
      const suggested =
        activeIndicators.length > 0
          ? `${currentTimeframe} ${activeIndicators.map((i) => getIndicatorLabel(i)).slice(0, 3).join(' + ')}`
          : `Clean ${currentTimeframe} candles`;
      setLayoutName(suggested);
    } else if (dialog.open) {
      dialog.close();
    }
  }, [saveOpen, activeIndicators, currentTimeframe]);

  // Safari closedby="any" fallback
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog || 'closedBy' in HTMLDialogElement.prototype) return;

    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    const onDown = (e: PointerEvent) => {
      pressedOutside = isOutside(e);
    };
    const onUp = (e: PointerEvent) => {
      if (pressedOutside && isOutside(e)) dialog.close();
      pressedOutside = false;
    };
    dialog.addEventListener('pointerdown', onDown);
    dialog.addEventListener('pointerup', onUp);
    return () => {
      dialog.removeEventListener('pointerdown', onDown);
      dialog.removeEventListener('pointerup', onUp);
    };
  }, []);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = layoutName.trim();
    if (!trimmed) return;
    setSaving(true);
    try {
      await onSaveLayout(trimmed);
      setSaveOpen(false);
    } finally {
      setSaving(false);
    }
  };

  const closePopover = () => {
    const el = popoverRef.current as (HTMLDivElement & { hidePopover?: () => void }) | null;
    if (el && typeof el.hidePopover === 'function') {
      try {
        el.hidePopover();
      } catch {
        // already hidden
      }
    }
  };

  return (
    <>
      <button
        type="button"
        className="btn-subtle"
        style={{ anchorName } as React.CSSProperties}
        popoverTarget={popoverId}
        title="Apply or manage saved chart layouts"
      >
        <Layers size={15} aria-hidden="true" />
        <span className="num">Layouts ({layouts.length})</span>
      </button>

      <button
        type="button"
        className="btn-subtle save-layout-toolbar-btn"
        title="Save the current timeframe and active indicators as a layout"
        onClick={() => setSaveOpen(true)}
      >
        <Bookmark size={15} aria-hidden="true" />
        <span>Save layout</span>
      </button>

      <div
        ref={popoverRef}
        id={popoverId}
        className="toolbar-popover"
        style={{ positionAnchor: anchorName } as React.CSSProperties}
        {...({ popover: 'auto' } as Record<string, string>)}
      >
        <div className="popover-header">
          <h2 className="popover-title">Saved chart layouts</h2>
          <button
            type="button"
            className="btn-subtle"
            onClick={() => {
              closePopover();
              setSaveOpen(true);
            }}
          >
            <Bookmark size={14} aria-hidden="true" />
            <span>Save current layout</span>
          </button>
        </div>

        <div className="popover-body">
          {layouts.length === 0 ? (
            <p className="text-muted" style={{ fontSize: 'var(--text-sm)' }}>
              No saved layouts yet. Save your active timeframe and indicators to reuse them.
            </p>
          ) : (
            <div className="preset-list">
              {layouts.map((layout) => {
                const isActive = layout.id === activeLayoutId;
                const indSummary =
                  layout.indicators.length > 0
                    ? layout.indicators.map((i) => getIndicatorLabel(i)).join(', ')
                    : 'Standard candlesticks';
                return (
                  <div key={layout.id} className="layout-row">
                    <button
                      type="button"
                      className="layout-apply-btn"
                      onClick={() => {
                        onApplyLayout(layout);
                        closePopover();
                      }}
                    >
                      <span className="layout-name">
                        {layout.name}
                        {isActive && (
                          <Check
                            size={14}
                            className="text-accent"
                            aria-hidden="true"
                            style={{ marginInlineStart: '6px', verticalAlign: '-2px' }}
                          />
                        )}
                      </span>
                      <span className="layout-meta num">
                        {layout.timeframe} · {indSummary}
                      </span>
                    </button>

                    {!layout.is_default && (
                      <button
                        type="button"
                        className="pill-remove"
                        aria-label={`Delete layout ${layout.name}`}
                        onClick={() => {
                          void onDeleteLayout(layout.id);
                        }}
                      >
                        <Trash2 size={14} aria-hidden="true" />
                      </button>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>

      <dialog
        ref={dialogRef}
        className="modal-dialog compact"
        aria-labelledby={dialogTitleId}
        onClose={() => {
          if (dialogRef.current) dialogRef.current.returnValue = '';
          setSaveOpen(false);
        }}
        {...({ closedby: 'any' } as Record<string, string>)}
      >
        <div className="modal-header">
          <h1 id={dialogTitleId} className="modal-title">
            Save chart layout
          </h1>
          <button
            type="button"
            className="btn-subtle"
            aria-label="Close save layout dialog"
            onClick={() => dialogRef.current?.close()}
          >
            <X size={16} aria-hidden="true" />
          </button>
        </div>

        <form onSubmit={handleSubmit}>
          <div className="modal-body">
            <div className="field-group">
              <label htmlFor={nameInputId} className="field-label">
                Layout name
              </label>
              <input
                id={nameInputId}
                type="text"
                className="text-input"
                maxLength={80}
                required
                value={layoutName}
                onChange={(e) => setLayoutName(e.target.value)}
                autoFocus
              />
            </div>

            <div className="text-muted" style={{ fontSize: 'var(--text-sm)' }}>
              Saves timeframe <strong style={{ color: 'var(--text-primary)' }}>{currentTimeframe}</strong> and{' '}
              {activeIndicators.length > 0 ? (
                <strong style={{ color: 'var(--text-primary)' }}>
                  {activeIndicators.map((i) => getIndicatorLabel(i)).join(', ')}
                </strong>
              ) : (
                <strong style={{ color: 'var(--text-primary)' }}>standard candlesticks</strong>
              )}
              .
            </div>
          </div>

          <div className="modal-footer">
            <button
              type="button"
              className="btn-subtle"
              onClick={() => dialogRef.current?.close()}
            >
              Cancel
            </button>
            <button type="submit" className="btn-primary" disabled={saving || !layoutName.trim()}>
              {saving ? 'Saving...' : 'Save layout'}
            </button>
          </div>
        </form>
      </dialog>
    </>
  );
}
