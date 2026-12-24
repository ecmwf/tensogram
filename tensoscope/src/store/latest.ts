/**
 * Tells asynchronous tasks of one kind whether they are still wanted: only the
 * one started last may publish what it produced.
 *
 * Call the returned function when a task starts, and ask what it returns before
 * publishing. Starting a task drops all earlier ones.
 */
export function latest(): () => () => boolean {
  let started = 0;
  return () => {
    const mine = ++started;
    return () => mine === started;
  };
}
