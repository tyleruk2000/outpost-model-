/**
 * The port the end-to-end suite's server listens on. The lab's server falls back to 8321
 * when PORT is empty, and 8321 is the owner's own lab (8399 the try-out copy), so a
 * harness server must never be started with an empty, unreadable or owner's port.
 *
 * - unset or empty (`MODELLAB_E2E_PORT=`): a spare port, as when it is unset;
 * - a whole number from 1024 to 65535 other than 8321 and 8399: that port;
 * - anything else: refused, with what to do instead.
 */

export const OWNER_PORTS = Object.freeze([8321, 8399]);

/**
 * @param {string | undefined} value the setting as given
 * @param {() => string | number} spare picks a spare port when none is given
 * @param {string} name the setting's name, for the message
 * @returns {string} the port, as text for the environment
 */
export function e2ePort(value, spare, name = "MODELLAB_E2E_PORT") {
  const text = (value ?? "").trim();
  if (text === "") return String(spare());
  if (!/^\d+$/.test(text)) {
    throw new Error(`${name} is "${value}", which is not a port number. Leave it unset for a spare port, or give a whole number from 1024 to 65535 other than ${OWNER_PORTS.join(" and ")}.`);
  }
  const port = Number(text);
  if (port < 1024 || port > 65535) {
    throw new Error(`${name} is ${port}, outside 1024 to 65535. Leave it unset for a spare port, or give a port in that range.`);
  }
  if (OWNER_PORTS.includes(port)) {
    throw new Error(`${name} is ${port}, the port of the owner's own lab (8321) or try-out copy (8399). The suite never listens there: leave it unset for a spare port, or give another.`);
  }
  return String(port);
}
