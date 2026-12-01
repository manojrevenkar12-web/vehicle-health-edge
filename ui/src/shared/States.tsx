export function Loading({ what }: { what: string }) {
  return <div className="state" role="status" aria-live="polite">Reading {what}…</div>;
}
export function ErrorState({ message }: { message: string }) {
  return (
    <div className="state" role="alert">
      <strong>This report could not be shown.</strong>
      {message} Run <code>vhe dev</code> to regenerate it.
    </div>
  );
}
export function Empty({ title, hint }: { title: string; hint: string }) {
  return (
    <div className="state">
      <strong>{title}</strong>
      {hint}
    </div>
  );
}
