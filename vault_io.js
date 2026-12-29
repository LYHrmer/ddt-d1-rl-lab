// Reuse Keel's detached 38-channel packets, calibrated Z16 and odometry.
import {KeelController} from './keel_io.js?v=782215519601';
import {Vault} from './vault_policy.js?v=782215519601';

export class VaultController extends KeelController {
  constructor(weights){super(weights,Vault)}
}
