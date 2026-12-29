// Reuse Keel's detached 38-channel packets, calibrated Z16 and odometry.
import {KeelController} from './keel_io.js';
import {Vault} from './vault_policy.js';

export class VaultController extends KeelController {
  constructor(weights){super(weights,Vault)}
}
