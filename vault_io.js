// Reuse Keel's detached 38-channel packets, calibrated Z16 and odometry.
import {KeelController} from './keel_io.js?v=03d0d88caf6f';
import {Vault} from './vault_policy.js?v=03d0d88caf6f';

export class VaultController extends KeelController {
  constructor(weights){super(weights,Vault)}
}
