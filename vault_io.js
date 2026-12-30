// Reuse Keel's detached 38-channel packets, calibrated Z16 and odometry.
import {KeelController} from './keel_io.js?v=acec2f4ad3a3';
import {Vault} from './vault_policy.js?v=acec2f4ad3a3';

export class VaultController extends KeelController {
  constructor(weights){super(weights,Vault)}
}
