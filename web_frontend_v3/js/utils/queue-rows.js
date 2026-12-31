// The rows of the filter queue. A field's handler keeps the row it was made for, so the row is changed where it is:
// a copy in its place would be lost to the next keystroke.
/** The version of the rows as they are stored. */
const QUEUE_VERSION = 2;

/**
 * What of a stored state is replaced, null when nothing: rows stored before this version were added switched off by
 * default, which had no effect then. They are switched on once.
 */
export function raisedQueue({ queueItems = [], queueVersion } = {}) {
  if (queueVersion === QUEUE_VERSION) return null;
  return { queueItems: queueItems.map((row) => ({ ...row, enabled: true })), queueVersion: QUEUE_VERSION };
}

export function updateRow(rows, row, changes) {
  Object.assign(row, changes);
  return rows;
}
