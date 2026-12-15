import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { Search, X } from 'lucide-react';
import type { UniverseItem } from '../types/api';
import { formatPct, formatPrice } from '../lib/format';

interface SymbolSearchDialogProps {
  open: boolean;
  onClose: () => void;
  universe: UniverseItem[];
  activeSymbol: string;
  onSelectSymbol: (symbol: string) => void;
}

type AssetFilter = 'all' | 'index' | 'stock';

function scoreMatch(item: UniverseItem, query: string): number {
  const q = query.trim().toLowerCase();
  if (!q) return item.asset_type === 'index' ? 100 : 10;
  const sym = item.symbol.toLowerCase();
  const name = item.name.toLowerCase();
  const sector = item.sector.toLowerCase();

  if (sym === q) return 1000;
  if (sym.startsWith(q)) return 600;
  if (sym.includes(q)) return 350;
  if (name.startsWith(q)) return 260;
  if (name.includes(q)) return 180;
  if (sector.includes(q)) return 90;

  // Lightweight subsequence fuzzy match on symbol
  let qi = 0;
  for (let i = 0; i < sym.length && qi < q.length; i += 1) {
    if (sym[i] === q[qi]) qi += 1;
  }
  return qi === q.length ? 50 : 0;
}

export function SymbolSearchDialog({
  open,
  onClose,
  universe,
  activeSymbol,
  onSelectSymbol,
}: SymbolSearchDialogProps) {
  const titleId = useId();
  const inputId = useId();
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);

  const [query, setQuery] = useState('');
  const [assetFilter, setAssetFilter] = useState<AssetFilter>('all');
  const [highlightedIdx, setHighlightedIdx] = useState(0);

  // Sync open prop with native showModal() / close()
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (open) {
      if (!dialog.open) {
        dialog.showModal();
      }
      setQuery('');
      setHighlightedIdx(0);
      requestAnimationFrame(() => inputRef.current?.focus());
    } else if (dialog.open) {
      dialog.close();
    }
  }, [open]);

  // Safari fallback for closedby="any" light dismiss (Modern Web Guidance)
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog || 'closedBy' in HTMLDialogElement.prototype) return;

    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };

    let pressedOutside = false;
    const onPointerDown = (e: PointerEvent) => {
      pressedOutside = isOutside(e);
    };
    const onPointerUp = (e: PointerEvent) => {
      if (pressedOutside && isOutside(e)) {
        dialog.close();
      }
      pressedOutside = false;
    };

    dialog.addEventListener('pointerdown', onPointerDown);
    dialog.addEventListener('pointerup', onPointerUp);
    return () => {
      dialog.removeEventListener('pointerdown', onPointerDown);
      dialog.removeEventListener('pointerup', onPointerUp);
    };
  }, []);

  const filtered = useMemo(() => {
    const list: Array<{ item: UniverseItem; score: number }> = [];
    for (const item of universe) {
      if (assetFilter !== 'all' && item.asset_type !== assetFilter) continue;
      const score = scoreMatch(item, query);
      if (score > 0) {
        list.push({ item, score });
      }
    }
    list.sort((a, b) => {
      if (b.score !== a.score) return b.score - a.score;
      return a.item.symbol.localeCompare(b.item.symbol);
    });
    return list.slice(0, 80).map((entry) => entry.item);
  }, [universe, query, assetFilter]);

  useEffect(() => {
    setHighlightedIdx(0);
  }, [query, assetFilter]);

  const handleSelect = (symbol: string) => {
    onSelectSymbol(symbol);
    onClose();
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setHighlightedIdx((prev) => Math.min(filtered.length - 1, prev + 1));
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setHighlightedIdx((prev) => Math.max(0, prev - 1));
    } else if (e.key === 'Enter' && filtered[highlightedIdx]) {
      e.preventDefault();
      handleSelect(filtered[highlightedIdx].symbol);
    }
  };

  return (
    <dialog
      ref={dialogRef}
      className="modal-dialog"
      aria-labelledby={titleId}
      onClose={() => {
        if (dialogRef.current) dialogRef.current.returnValue = '';
        onClose();
      }}
      {...({ closedby: 'any' } as Record<string, string>)}
    >
      <div className="modal-header">
        <h1 id={titleId} className="modal-title">
          Search NSE symbols and indices
        </h1>
        <button
          type="button"
          className="btn-subtle"
          aria-label="Close symbol search"
          onClick={() => dialogRef.current?.close()}
        >
          <X size={16} aria-hidden="true" />
        </button>
      </div>

      <div className="modal-body" style={{ paddingBlockEnd: '12px' }}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
          <label htmlFor={inputId} className="visually-hidden">
            Filter by symbol, company name, or sector
          </label>
          <div className="search-input-wrap">
            <Search size={16} aria-hidden="true" className="text-muted" />
            <input
              ref={inputRef}
              id={inputId}
              type="search"
              className="search-input"
              placeholder="Type symbol, company, or sector (for example RELIANCE, Bank, NIFTY)"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={handleKeyDown}
              autoComplete="off"
              autoFocus
            />
          </div>

          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '8px' }}>
            <div className="segmented" role="group" aria-label="Asset type filter">
              {(
                [
                  ['all', 'All'],
                  ['index', 'Indices'],
                  ['stock', 'Nifty 500'],
                ] as const
              ).map(([value, label]) => (
                <button
                  key={value}
                  type="button"
                  className="segmented-item"
                  aria-pressed={assetFilter === value}
                  onClick={() => setAssetFilter(value)}
                >
                  {label}
                </button>
              ))}
            </div>
            <span className="text-muted num" style={{ fontSize: 'var(--text-sm)' }}>
              {filtered.length} shown of {universe.length}
            </span>
          </div>
        </div>
      </div>

      <div className="search-results">
        {filtered.length === 0 ? (
          <div style={{ padding: '24px 20px', color: 'var(--text-muted)' }}>
            No matching NSE symbols found for "{query}".
          </div>
        ) : (
          filtered.map((item, idx) => {
            const isUp = item.change_pct >= 0;
            const isSelected = item.symbol === activeSymbol;
            return (
              <button
                key={item.symbol}
                type="button"
                className={`search-row${idx === highlightedIdx ? ' is-highlighted' : ''}`}
                onClick={() => handleSelect(item.symbol)}
                onMouseEnter={() => setHighlightedIdx(idx)}
              >
                <div className="search-row-left">
                  <div className="search-row-symbol">
                    <span className="setup-symbol">{item.symbol}</span>
                    <span className="text-muted" style={{ fontSize: 'var(--text-sm)' }}>
                      {item.asset_type === 'index' ? 'Index' : item.sector}
                    </span>
                    {isSelected && (
                      <span className="text-accent" style={{ fontSize: 'var(--text-sm)' }}>
                        Current
                      </span>
                    )}
                  </div>
                  <span className="search-row-name">{item.name}</span>
                </div>

                <div className="setup-price-block">
                  <span className="mono" style={{ fontSize: 'var(--text-body)', color: 'var(--text-primary)' }}>
                    {formatPrice(item.last_close)}
                  </span>
                  <span
                    className={`mono ${isUp ? 'text-bull' : 'text-bear'}`}
                    style={{ fontSize: 'var(--text-sm)' }}
                  >
                    {formatPct(item.change_pct)}
                  </span>
                </div>
              </button>
            );
          })
        )}
      </div>
    </dialog>
  );
}
