/**
 * What crosses the network when this lab checks a machine, drawn in HTML so it reads the
 * same as text and stacks on a phone: the control lab on one side, the machine on the
 * other, and between them the two signed requests a check makes (`hello`, then
 * `status`, `controller_routes.check_machine`) with what each carries back
 * (`schemas.Hello`, `schemas.Status`). An add sends the `hello` alone.
 */

export function FleetDiagram() {
  return (
    <figure className="fleet-diagram" aria-labelledby="fleet-diagram-caption">
      <figcaption className="fleet-diagram__caption" id="fleet-diagram-caption">What a check sends and what comes back</figcaption>
      <div className="fleet-diagram__parts">
        <div className="fleet-diagram__lab">
          <p className="fleet-diagram__name">This lab, the control lab</p>
          <p className="fleet-diagram__holds">Holds each machine's name, address, identity and fleet key.</p>
        </div>
        <ol className="fleet-diagram__messages">
          <li>
            <p className="fleet-diagram__out"><span aria-hidden="true">→ </span>hello: this lab's identity and name</p>
            <p className="fleet-diagram__back"><span aria-hidden="true">← </span>the machine's identity, name, operating system, lab and fleet protocol versions, devices, memory, free disk and room in its queue</p>
          </li>
          <li>
            <p className="fleet-diagram__out"><span aria-hidden="true">→ </span>status</p>
            <p className="fleet-diagram__back"><span aria-hidden="true">← </span>what it is training (kind, step and device, not the run's name) and how many runs wait</p>
          </li>
          <li className="fleet-diagram__rule">Each request and each answer is signed with the fleet key; the key itself is never sent.</li>
        </ol>
        <div className="fleet-diagram__lab">
          <p className="fleet-diagram__name">A machine: another lab with fleet access on</p>
          <p className="fleet-diagram__holds">Holds its own fleet key and identity, its data, its runs and its queue.</p>
        </div>
      </div>
    </figure>
  );
}
